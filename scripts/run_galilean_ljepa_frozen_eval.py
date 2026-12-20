#!/usr/bin/env python3
"""Frozen Galilean L-JEPA evaluation: Dev-19 freeze, synthetic probes, Archive-118, Holdout-131.

Phases (run strictly in order; each later phase reads `frozen_mode` from the Dev-19 JSON):
  1. `dev19_freeze` : `Galilean_LJEPA_Prefix` vs `Galilean_LJEPA_Trailing` on Dev-19 (n=19, 3 seeds),
                      pre-registered freeze rule, then `Galilean_LJEPA_Untrained_Rand` (frozen mode).
  2. `probes`       : synthetic K=9 Probe A (impulse / persistent level shift / 2x frequency) and
                      Probe B (+15 sigma offset exactness, post-shift FPR, in-window step settling).
  3. `archive118`   : frozen 3-arm evaluation on the untouched Archive-118 suite.
  4. `holdout131`   : frozen 3-arm evaluation on the untouched Holdout-131 suite.
  5. `summarize`    : joins verified baseline CSVs; overall / per-dataset / LODO / paired statistics.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
from src.models.galilean_ljepa import build_galilean_ljepa, galilean_prefix_center
from src.config import CSMConfig

from scripts.run_fluid_v2_dev19_bakeoff import FairZeroParamControls, _paired_tests, _record_scores, _stream_rule_table
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.analyze_fluid_vs_sota import _dataset_breakdown
from scripts.run_laminar_paired_benchmarks import C, S, W, _fast_val_checkpoint_train, load_stream
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, _settling_time, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules, saliency_rms_np
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from src.scoring.laminar_panel import stabilize_whitened_subblocks

SEEDS: tuple[int, ...] = (42, 123, 456)
RULES: tuple[str, ...] = ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05")
BASE, UNTRAINED, CONTROL = "Galilean_LJEPA_Base_ZCA", "Galilean_LJEPA_Untrained_Rand", "Unwhitened_MultiLagDiff_ZeroPred"
PREFIX_ARM, TRAILING_ARM = "Galilean_LJEPA_Prefix", "Galilean_LJEPA_Trailing"
FROZEN_ARMS: tuple[str, ...] = (BASE, UNTRAINED, CONTROL)
SUITE_N = {"dev19": 19, "archive118": 118, "holdout131": 131}
FREEZE_MIN_GAIN, FREEZE_MAX_HFPR, FREEZE_MIN_PA1 = 0.010, 0.015, 0.500
CFG = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
TABLE_COLS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "pr_auc", "event_recall", "er_excess_perm",
    "f1", "hold_fpr", "test_fpr", "n_params", "seed_time_s",
)
LODO_METRICS: tuple[str, ...] = ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr")
HOLD_GROUPS: dict[str, tuple[str, ...]] = {"ECG (MITDB+SVDB)": ("MITDB", "SVDB"), "CICIDS": ("cicids",)}
REFS: dict[str, tuple[tuple[str, tuple[str, ...], str], ...]] = {
    "dev19": (
        ("reports/fluid_sota_dev19.csv", ("FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel"), ""),
        ("reports/fluid_v2_dev19.csv", (CONTROL,), ""),
        ("reports/option_a_dev19.csv", ("Centered_MultiLagDiff_ZeroPred", "Centered_AE"), ""),
        ("reports/fluid_v3_rootcause_dev19.csv", ("Galilean_LJEPA_Base_ZCA", "FluidFlow_Untrained_Rand"), "RC_"),
    ),
    "archive118": (
        ("reports/fluid_sota_arch118_shard*.csv", ("FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel"), ""),
        ("reports/option_a_arch118.csv", ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"), ""),
        ("reports/spectralns_round2_arch118.csv", ("Centered_ZeroPred",), ""),
        ("reports/fluid_ad_arch118.csv", ("SpectralNS_ShockOnly",), ""),
        ("reports/r6_external_shard*.csv", ("TimesNet", "TranAD", "AnomalyTransformer", "NCAD", "PCA-LinPred-LN"), ""),
        ("reports/r7_recent_ext_shard*.csv", ("CATCH", "DCdetector"), ""),
    ),
    "holdout131": (
        ("reports/fluid_sota_holdout131_shard*.csv", ("FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel"), ""),
        ("reports/option_a_holdout131.csv", ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"), ""),
        ("reports/spectralns_round2_holdout131.csv", ("Centered_ZeroPred",), ""),
        ("reports/fluid_ad_holdout131.csv", ("SpectralNS_ShockOnly",), ""),
        ("reports/r8_prospective_ext_shard*.csv", ("CATCH", "NCAD", "PCA-LinPred-LN"), ""),
    ),
}
FMT = lambda x: f"{x:.4f}" if isinstance(x, float) and math.isfinite(x) else str(x)  # noqa: E731


def _paths(smoke: bool) -> dict[str, Path]:
    tag = "_smoke" if smoke else ""
    rep = ROOT / "reports"
    return {
        "dev19_csv": rep / f"galilean_ljepa_dev19{tag}.csv", "dev19_json": rep / f"galilean_ljepa_dev19{tag}.json",
        "probes_json": rep / f"galilean_ljepa_probes{tag}.json",
        "archive118_csv": rep / f"galilean_ljepa_arch118{tag}.csv", "holdout131_csv": rep / f"galilean_ljepa_holdout131{tag}.csv",
        "summary_json": rep / f"galilean_ljepa_frozen_summary{tag}.json",
    }


def _arm_cfg(arm: str, frozen_mode: Optional[str]) -> tuple[bool, Optional[str]]:
    """Return `(trained, target_mode)` for a Galilean arm."""
    table = {PREFIX_ARM: (True, "prefix"), TRAILING_ARM: (True, "trailing"), BASE: (True, frozen_mode), UNTRAINED: (False, frozen_mode)}
    trained, mode = table[arm]
    if mode not in ("prefix", "trailing"):
        raise RuntimeError(f"Arm {arm} requires a frozen target_mode; run --phase dev19_freeze first.")
    return trained, mode


# --------------------------------------------------------------------------------------------
# Frozen per-(stream, seed) scorers
# --------------------------------------------------------------------------------------------
class GalileanScorer:
    """Galilean L-JEPA fit on `X_fit` + `X_q`-stabilized ZCA-softmax saliency (`ZCA_Softmax` head)."""

    def __init__(self, sp: dict[str, Any], k_ch: int, seed: int, device: torch.device, target_mode: str, trained: bool) -> None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.model = build_galilean_ljepa(k_ch, device, target_mode=target_mode, untrained_identity=not trained)
        if trained:
            _fast_val_checkpoint_train(self.model, sp["tr_w"], sp["val_mon_w"], CFG, device, epochs=12, patience=4)
        else:
            self._fit_encoder_centroid(sp["tr_w"], device)
        self.model.fit_resolvent_whitening(sp["tr_w"], context_len=C, batch_size=512)
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))
        post_raw, post_white = self.model.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=2048)
        q_sl, va_sl = slice(sp["q_start"], sp["q_end"]), slice(sp["offset_va"], None)
        self.q_white, self.q_raw = post_white[q_sl].copy(), post_raw[q_sl].copy()
        self.n_cal_w = len(sp["va_w"]) // 2
        self.va_scores = self._saliency(post_white[va_sl], post_raw[va_sl])
        del post_raw, post_white

    @torch.no_grad()
    def _fit_encoder_centroid(self, tr_w: np.ndarray, device: torch.device) -> None:
        """0-epoch knockout: populate the encoder running centroid on `X_fit` via its own train-mode EMA.

        Without this, an untrained `LaminarEncoder` falls back to eval-time batch-mean centering, which
        couples each test score to up to 2048 neighbouring (including future) windows. Zero gradient steps.
        """
        self.model.train()
        perm = np.random.permutation(len(tr_w))
        for i in range(0, len(perm), 64):
            self.model(torch.from_numpy(np.ascontiguousarray(tr_w[np.sort(perm[i : i + 64]), :C])).float().to(device))
            self.model.update_target_encoder(None)  # target == context at init, so this copies buffers only
        self.model.eval()

    def _saliency(self, white: np.ndarray, raw: np.ndarray) -> np.ndarray:
        # `stabilize_whitened_subblocks` is row-wise once frozen on `X_q`; the second slot is a 1-row dummy.
        ew, _ = stabilize_whitened_subblocks(white, white[:1], raw, raw[:1], self.n_cal_w, self.q_white, self.q_raw)
        return saliency_rms_np(ew.reshape(len(ew), -1))

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        raw, white = self.model.extract_raw_and_whitened_residuals(windows, context_len=C, batch_size=2048)
        return self._saliency(white, raw)


class ControlScorer:
    """Zero-parameter `Unwhitened_MultiLagDiff_ZeroPred` (lags 1/4/16, scalar RMS, no 1/0.05 clamp)."""

    n_params = 0

    def __init__(self, sp: dict[str, Any], device: torch.device) -> None:
        self.ctrl = FairZeroParamControls(device=device).fit(sp["tr_w"])
        self.va_scores = self.score_windows(sp["post_w"][int(sp["offset_va"]) :])

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        return self.ctrl.score_windows(windows)[CONTROL]


def _make_scorer(arm: str, sp: dict[str, Any], k_ch: int, seed: int, device: torch.device, frozen_mode: Optional[str]):
    if arm == CONTROL:
        return ControlScorer(sp, device)
    trained, mode = _arm_cfg(arm, frozen_mode)
    return GalileanScorer(sp, k_ch, seed, device, target_mode=str(mode), trained=trained)


# --------------------------------------------------------------------------------------------
# Suite runner (serialized, atomic per-stream checkpointing, resume-safe)
# --------------------------------------------------------------------------------------------
def run_suite(
    suite: str, arms: tuple[str, ...], out_csv: Path, seeds: tuple[int, ...], device: torch.device,
    frozen_mode: Optional[str], resume: bool, max_streams: Optional[int] = None,
) -> pd.DataFrame:
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records") if (resume and out_csv.exists()) else []
    )
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        todo = [(int(sd), arm) for sd in seeds for arm in arms if (str(ds), str(ch), int(sd), arm) not in done]
        if not todo:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        if any(arm == CONTROL for _, arm in todo):
            ts = time.perf_counter()
            ctrl = ControlScorer(sp, device)
            te_c = ctrl.score_windows(sp["te_w"])
            dt_c = float(time.perf_counter() - ts)
            for sd, arm in todo:
                if arm == CONTROL:
                    _record_scores(CONTROL, ctrl.va_scores, te_c, sp, ds, ch, k_ch, t_nom, sd, 0, dt_c, y, cache, rows)
                    done.add((str(ds), str(ch), sd, CONTROL))
            del ctrl, te_c
        for sd, arm in todo:
            if arm == CONTROL:
                continue
            ts = time.perf_counter()
            scorer = _make_scorer(arm, sp, k_ch, sd, device, frozen_mode)
            te_s = scorer.score_windows(sp["te_w"])
            dt = float(time.perf_counter() - ts)
            _record_scores(arm, scorer.va_scores, te_s, sp, ds, ch, k_ch, t_nom, sd, scorer.n_params, dt, y, cache, rows)
            done.add((str(ds), str(ch), sd, arm))
            del scorer, te_s
        del sp, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(f"[GLJEPA {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Statistics helpers
# --------------------------------------------------------------------------------------------
def _holm(pvals: list[float]) -> list[float]:
    order, adj, run = np.argsort(pvals), np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * float(pvals[i])))
        adj[i] = run
    return adj.tolist()


def _contrasts(s_avg: pd.DataFrame, focals: list[str], comps: list[str]) -> list[dict[str, Any]]:
    rows = _paired_tests(s_avg, focals, {f: [c for c in comps if c != f] for f in focals})
    for key in {(r["focal"], r["metric"]) for r in rows}:
        grp = [r for r in rows if (r["focal"], r["metric"]) == key]
        for r, ph in zip(grp, _holm([g["p_wilcoxon"] for g in grp])):
            r["p_holm"] = float(ph)
    return rows


def _load_with_refs(suite: str, new_csv: Path) -> tuple[pd.DataFrame, list[str]]:
    df_new = pd.read_csv(new_csv, dtype={"dataset": str, "channel": str})
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    new_models, streams = set(df_new["model"].unique()), set(df_new["stream"].unique())
    frames, loaded = [df_new], []
    for pat, keep, prefix in REFS[suite]:
        paths = sorted(glob.glob(str(ROOT / pat)))
        if not paths:
            continue
        ref = pd.concat([pd.read_csv(p, dtype={"dataset": str, "channel": str}) for p in paths], ignore_index=True)
        ref["stream"] = ref["dataset"].astype(str) + ":" + ref["channel"].astype(str)
        sub = ref[ref["model"].isin(keep) & ref["stream"].isin(streams)].copy()
        sub["model"] = prefix + sub["model"].astype(str)
        sub = sub[~sub["model"].isin(new_models)]
        if not sub.empty:
            frames.append(sub)
            loaded.append(pat)
        del ref
    return pd.concat(frames, ignore_index=True), loaded


def _lodo(s_avg: pd.DataFrame, focal: str, comps: list[str]) -> dict[str, Any]:
    """Leave-one-dataset-out model means plus focal-vs-comparator paired Wilcoxon on `pA@5`."""
    out: dict[str, Any] = {}
    for ds_out in sorted(s_avg["dataset"].unique()):
        sub = s_avg[s_avg["dataset"] != ds_out]
        tbl = sub.groupby("model", as_index=False)[list(LODO_METRICS)].mean().sort_values("pauc_er_05", ascending=False)
        piv = sub.pivot_table(index="stream", columns="model", values="pauc_er_05")
        tests = {}
        for c in comps:
            if focal in piv and c in piv:
                d = (piv[focal] - piv[c]).dropna().to_numpy(float)
                p = 1.0 if (len(d) < 2 or np.all(np.abs(d) < 1e-12)) else float(stats.wilcoxon(d).pvalue)
                tests[c] = {"n": int(len(d)), "diff_pA5": float(d.mean()) if len(d) else float("nan"), "p_wilcoxon": p}
        rank = int(tbl["model"].tolist().index(focal)) + 1 if focal in set(tbl["model"]) else -1
        out[ds_out] = {"n_streams": int(sub["stream"].nunique()), "focal_rank_pA5": rank, "table": tbl.to_dict("records"), "vs": tests}
    return out


def _summarize_frame(df: pd.DataFrame, focals: list[str], title: str, groups: Optional[dict[str, tuple[str, ...]]] = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"rules": {}, "per_dataset": {}, "macro_dataset": {}, "groups": {}, "lodo": {}, "contrasts": {}}
    for rule in RULES:
        s_avg = _stream_rule_table(df, rule)
        if s_avg.empty:
            continue
        tbl = s_avg.groupby("model", as_index=False)[[c for c in TABLE_COLS if c in s_avg.columns]].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        sort_col = "pauc_er_05" if rule in ("cal0.005", "SPOT") else "er_excess_perm"
        tbl = tbl.sort_values(sort_col, ascending=False)
        payload["rules"][rule] = tbl.to_dict("records")
        models = sorted(tbl["model"].tolist())
        per_ds, macro = _dataset_breakdown(s_avg, models)
        payload["per_dataset"][rule], payload["macro_dataset"][rule] = per_ds.to_dict("records"), macro.to_dict("records")
        show = [c for c in ("model", "n_streams", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr") if c in tbl]
        print(f"\n=== {title} OVERALL ({rule}) ===\n{tbl[show].to_string(index=False, float_format=FMT)}")
        if groups:
            g_rows = []
            for g_name, ds_set in groups.items():
                g = s_avg[s_avg["dataset"].isin(ds_set)].groupby("model", as_index=False)[[c for c in show[2:] if c in s_avg]].mean()
                g.insert(0, "group", g_name)
                g_rows.append(g)
            g_df = pd.concat(g_rows, ignore_index=True)
            payload["groups"][rule] = g_df.to_dict("records")
            if rule == "cal0.005":
                print(f"\n=== {title} GROUP BREAKDOWN ({rule}) ===\n{g_df.sort_values(['group', 'pauc_er_05'], ascending=[True, False]).to_string(index=False, float_format=FMT)}")
        comps = [m for m in models if m not in focals]
        if rule in ("cal0.005", "SPOT"):
            payload["contrasts"][rule] = _contrasts(s_avg, focals, comps + [f for f in focals if f != focals[0]])
        if rule == "cal0.005":
            for metric in ("pauc_er_05", "event_recall", "test_fpr"):
                piv = per_ds.pivot(index="model", columns="dataset", values=metric)
                piv[f"Macro{piv.shape[1]}"] = piv.mean(axis=1)
                print(f"\n=== {title} PER-DATASET {metric} ({rule}) ===\n{piv.sort_values(piv.columns[-1], ascending=(metric == 'test_fpr')).to_string(float_format=FMT)}")
            payload["lodo"][rule] = _lodo(s_avg, focals[0], comps)
            cdf = pd.DataFrame(payload["contrasts"][rule])
            if not cdf.empty:
                sub = cdf[cdf["metric"].isin(["pauc_er_05", "pauc_er_01", "event_recall", "test_fpr"])]
                cols = ["focal", "comparator", "metric", "n_streams", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh", "p_holm", "p_cluster"]
                print(f"\n=== {title} PAIRED CONTRASTS ({rule}) ===\n{sub[cols].to_string(index=False, float_format=FMT)}")
    return payload


# --------------------------------------------------------------------------------------------
# Phase 1: Dev-19 pre-freeze selection
# --------------------------------------------------------------------------------------------
def _freeze_decision(df: pd.DataFrame) -> dict[str, Any]:
    s_avg = _stream_rule_table(df, "cal0.005")
    tbl = s_avg.groupby("model")[["pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr"]].mean()
    if s_avg[s_avg["model"].isin([PREFIX_ARM, TRAILING_ARM])].groupby("model")["stream"].nunique().min() != 19:
        raise RuntimeError("Freeze decision requires complete Dev-19 coverage (n=19) for both arms.")
    p, t = tbl.loc[PREFIX_ARM], tbl.loc[TRAILING_ARM]
    gain = float(t["pauc_er_05"] - p["pauc_er_05"])
    pick_trailing = gain >= FREEZE_MIN_GAIN and float(t["hold_fpr"]) <= FREEZE_MAX_HFPR and float(t["pauc_er_01"]) >= FREEZE_MIN_PA1
    return {
        "frozen_mode": "trailing" if pick_trailing else "prefix",
        "rule": f"trailing iff dpA@5 >= {FREEZE_MIN_GAIN} and hFPR <= {FREEZE_MAX_HFPR} and pA@1 >= {FREEZE_MIN_PA1}",
        "prefix": {k: float(v) for k, v in p.items()}, "trailing": {k: float(v) for k, v in t.items()}, "delta_pA5": gain,
    }


def phase_dev19(paths: dict[str, Path], seeds: tuple[int, ...], device: torch.device, resume: bool, max_streams: Optional[int]) -> str:
    run_suite("dev19", (PREFIX_ARM, TRAILING_ARM), paths["dev19_csv"], seeds, device, None, resume, max_streams)
    df = pd.read_csv(paths["dev19_csv"], dtype={"dataset": str, "channel": str})
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    decision = _freeze_decision(df) if max_streams is None else {"frozen_mode": "prefix", "rule": "smoke (no decision)"}
    mode = decision["frozen_mode"]
    print(f"\n[FREEZE] {json.dumps(decision, indent=1)}", flush=True)
    run_suite("dev19", (UNTRAINED,), paths["dev19_csv"], seeds, device, mode, True, max_streams)
    df_all, loaded = _load_with_refs("dev19", paths["dev19_csv"])
    payload = {"meta": {"suite": "dev19", "seeds": list(seeds), "loaded_refs": loaded}, "freeze": decision, "frozen_mode": mode}
    payload.update(_summarize_frame(df_all, [PREFIX_ARM, TRAILING_ARM], "DEV-19"))
    atomic_write_json(payload, paths["dev19_json"])
    print(f"\nSaved Dev-19 JSON -> {paths['dev19_json']} (FROZEN_MODE={mode})", flush=True)
    return mode


def _load_frozen_mode(paths: dict[str, Path]) -> str:
    if not paths["dev19_json"].exists():
        raise FileNotFoundError(f"{paths['dev19_json']} missing: run --phase dev19_freeze first (fail closed).")
    mode = json.loads(paths["dev19_json"].read_text(encoding="utf-8"))["frozen_mode"]
    if mode not in ("prefix", "trailing"):
        raise RuntimeError(f"Invalid frozen_mode '{mode}'.")
    return str(mode)


# --------------------------------------------------------------------------------------------
# Phase 2: synthetic probes (K=9 coupled multi-frequency generator)
# --------------------------------------------------------------------------------------------
STEP_HORIZON, STEP_T0 = 2 * W, 600


class ProbeBundle:
    """Frozen per-seed 3-arm bundle trained on nominal synthetic telemetry under the 5-block protocol."""

    def __init__(self, seed: int, device: torch.device, mode: str) -> None:
        self.seed = int(seed)
        self.train = generate_nominal_telemetry(T_TRAIN_NOM, seed=seed * 100 + 1)
        sp = _split_nominal_5block_post(self.train, generate_nominal_telemetry(W + 64, seed=seed * 100 + 2))
        n = len(self.train)
        n_fit = (n - int(n * 0.35)) - max(416, int(n * 0.22))
        sd = self.train[:n_fit].astype(np.float64).std(0)
        self.pre_sc = np.where(sd < 1e-8, 1.0, np.maximum(sd, 0.01))
        self.scorers = {arm: _make_scorer(arm, sp, K_CHANNELS, seed, device, mode) for arm in FROZEN_ARMS}
        self.cal: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for arm, sc in self.scorers.items():
            v_s, _, _ = _series((sc.va_scores, sc.va_scores[:1]), sp["len_va"], W, "trailing")
            h = len(v_s) // 2
            self.cal[arm] = (v_s[:h], v_s[h + S :], float(_rate_threshold(v_s[:h], 0.005)))

    def te_windows(self, x: np.ndarray) -> np.ndarray:
        return _split_nominal_5block_post(self.train, x)["te_w"]

    def score(self, x: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        te_w, out, tm = self.te_windows(x), {}, None
        for arm, sc in self.scorers.items():
            te = sc.score_windows(te_w)
            _, out[arm], tm = _series((te[:1], te), W, len(x), "trailing")
        return out, tm


def _probe_a_streams(seed: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    x1 = generate_nominal_telemetry(3500, seed=seed * 100 + 11)
    y1 = np.zeros(len(x1), dtype=np.int64)
    for ep, t0 in enumerate((600, 1200, 1800, 2400, 3000)):
        x1[t0 : t0 + 12, [(2 * ep + j) % K_CHANNELS for j in range(3)]] += 5.0
        y1[t0 : t0 + 12] = 1
    x2 = generate_nominal_telemetry(4800, seed=seed * 100 + 33)
    y2 = np.zeros(len(x2), dtype=np.int64)
    for t0 in (600, 2000, 3400):
        x2[t0 : t0 + 800] += 5.0
        y2[t0 : t0 + 800] = 1
    x3 = generate_nominal_telemetry(4100, seed=seed * 100 + 22)
    y3 = np.zeros(len(x3), dtype=np.int64)
    for ep, t0 in enumerate((600, 1300, 2000, 2700, 3400)):
        x3[t0 : t0 + 256] = generate_nominal_telemetry(512, seed=seed * 100 + 50 + ep)[::2]  # all spectral content doubled
        y3[t0 : t0 + 256] = 1
    return [("A1_Impulse_5sigma_12step", x1, y1), ("A2_LevelShift_5sigma_800step", x2, y2), ("A3_Frequency_2x_256step", x3, y3)]


def _probe_a(bundle: ProbeBundle, rows: list[dict[str, Any]]) -> None:
    for name, x, y in _probe_a_streams(bundle.seed):
        scores, tm = bundle.score(x)
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        for arm, t_s in scores.items():
            c_, h_, tau = bundle.cal[arm]
            onset = [float(np.any(t_s[a : min(b, a + S)] > tau)) for a, b in segs]
            inwin = [(int(np.sum(t_s[a + S : min(b, a + W)] > tau)), max(0, min(b, a + W) - (a + S))) for a, b in segs]
            plat = [(int(np.sum(t_s[a + W : b] > tau)), max(0, b - (a + W))) for a, b in segs]
            ratio = lambda lst: float(sum(u for u, _ in lst) / sum(v for _, v in lst)) if sum(v for _, v in lst) else float("nan")  # noqa: E731
            meta = {"probe": "ProbeA", "scenario": name, "seed": bundle.seed, "n_params": bundle.scorers[arm].n_params, "tau_cal005": tau,
                    "onset_er_cal005": float(np.mean(onset)), "inwindow_recall_cal005": ratio(inwin), "plateau_recall_cal005": ratio(plat)}
            eval_curve_and_rules(meta, arm, c_, h_, t_s, y_tl, segs, bundle.seed, rows, include_spot=True)


def _probe_b(bundle: ProbeBundle, device: torch.device, rows: list[dict[str, Any]]) -> None:
    x_nom = generate_nominal_telemetry(3000, seed=bundle.seed * 100 + 66)
    te_w = np.ascontiguousarray(bundle.te_windows(x_nom)[:256], dtype=np.float64)
    probe = np.concatenate([te_w, te_w + 15.0], axis=0)
    prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        b64 = torch.from_numpy(probe).to(device)
        c_out, t_out = galilean_prefix_center(b64[:, :C], b64[:, C:])
        f64_err = max(float((c_out[:256] - c_out[256:]).abs().max()), float((t_out[:256] - t_out[256:]).abs().max()))
        shift = {}
        for arm, sc in bundle.scorers.items():
            s = sc.score_windows(probe.astype(np.float32))
            d = np.abs(s[:256] - s[256:])
            shift[arm] = (float(d.max()), float((d / np.maximum(1.0, np.abs(s[:256]))).max()))
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev
    base, _ = bundle.score(x_nom)
    shifted, _ = bundle.score(x_nom + (15.0 * bundle.pre_sc).astype(np.float32))
    for arm in bundle.scorers:
        tau = bundle.cal[arm][2]
        rows.append({"probe": "ProbeB_Offset15", "seed": bundle.seed, "model": arm, "tau_cal005": tau, "f64_center_err": f64_err,
                     "shift15_abs_err_noTF32": shift[arm][0], "shift15_rel_err_noTF32": shift[arm][1],
                     "fpr_nominal": float(np.mean(base[arm] > tau)), "fpr_post_shift15": float(np.mean(shifted[arm] > tau)),
                     "stream_max_abs_diff": float(np.max(np.abs(base[arm] - shifted[arm])))})
    x_b = generate_nominal_telemetry(STEP_T0 + STEP_HORIZON + 64, seed=bundle.seed * 100 + 77)
    base, tm = bundle.score(x_b)
    i0 = STEP_T0 - int(np.flatnonzero(tm)[0])
    for amp in (5.0, 10.0):
        x_st = x_b.copy()
        x_st[STEP_T0:] += (amp * bundle.pre_sc).astype(np.float32)
        sc_st, _ = bundle.score(x_st)
        for arm in bundle.scorers:
            tau = max(bundle.cal[arm][2], 1e-9)
            s_post, s_ref = sc_st[arm][i0 : i0 + STEP_HORIZON], base[arm][i0 : i0 + STEP_HORIZON]
            settle, sat = _settling_time(s_post, tau)
            rows.append({"probe": "ProbeB_Step", "seed": bundle.seed, "model": arm, "step_sigma": amp, "tau_cal005": tau,
                         "peak_score_to_cutoff": float(np.max(s_post) / tau), "fa_steps_total": int(np.sum(s_post > tau)),
                         "fa_steps_in_64": int(np.sum(s_post[:S] > tau)), "fa_steps_64_to_W": int(np.sum(s_post[S:W] > tau)),
                         "fa_steps_post_W": int(np.sum(s_post[W:] > tau)), "fa_steps_nominal_ref": int(np.sum(s_ref > tau)),
                         "recovery_steps": int(settle), "never_recovers": int(sat),
                         "post_W_max_abs_diff_vs_ref": float(np.max(np.abs(s_post[W - 1 :] - s_ref[W - 1 :])))})


def phase_probes(paths: dict[str, Path], seeds: tuple[int, ...], device: torch.device) -> None:
    mode = _load_frozen_mode(paths)
    a_rows: list[dict[str, Any]] = []
    b_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for sd in seeds:
        bundle = ProbeBundle(sd, device, mode)
        _probe_a(bundle, a_rows)
        _probe_b(bundle, device, b_rows)
        del bundle
        gc.collect()
        print(f"[PROBES] seed={sd} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    df_a, df_b = pd.DataFrame(a_rows), pd.DataFrame(b_rows)
    spot_pr = df_a[df_a["rule"] == "SPOT"][["scenario", "seed", "model", "pr_auc"]]
    a_cols = ["event_recall", "onset_er_cal005", "inwindow_recall_cal005", "plateau_recall_cal005", "f1", "pr_auc", "pauc_er_05", "pauc_er_01", "test_fpr", "hold_fpr"]
    payload: dict[str, Any] = {"meta": {"frozen_mode": mode, "seeds": list(seeds), "k_channels": K_CHANNELS, "step_horizon": STEP_HORIZON}, "probe_a": {}}
    for rule in ("cal0.005", "SPOT"):
        sub = df_a[df_a["rule"] == rule].drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["scenario", "seed", "model"], how="left")
        g = sub.groupby(["scenario", "model"], as_index=False)[[c for c in a_cols if c in sub]].mean()
        payload["probe_a"][rule] = g.to_dict("records")
        print(f"\n=== PROBE A ({rule}, {len(seeds)}-seed mean, FROZEN_MODE={mode}) ===\n{g.to_string(index=False, float_format=FMT)}")
    for probe in ("ProbeB_Offset15", "ProbeB_Step"):
        sub = df_b[df_b["probe"] == probe].dropna(axis=1, how="all")
        keys = ["model"] + (["step_sigma"] if probe == "ProbeB_Step" else [])
        num = [c for c in sub.select_dtypes("number").columns if c not in ("seed", "step_sigma")]
        g = sub.groupby(keys, as_index=False)[num].agg("max" if probe == "ProbeB_Offset15" else "mean")
        payload[probe] = {"agg": g.to_dict("records"), "per_seed": sub.to_dict("records")}
        print(f"\n=== {probe} ({'max' if probe == 'ProbeB_Offset15' else 'mean'} over seeds) ===\n{g.to_string(index=False, float_format=FMT)}")
    atomic_write_json(payload, paths["probes_json"])
    print(f"\nSaved probes JSON -> {paths['probes_json']} ({time.perf_counter() - t0:.1f}s)", flush=True)


# --------------------------------------------------------------------------------------------
# Phase 5: summary across suites
# --------------------------------------------------------------------------------------------
def phase_summarize(paths: dict[str, Path]) -> None:
    mode = _load_frozen_mode(paths)
    payload: dict[str, Any] = {"meta": {"frozen_mode": mode, "focal": BASE, "n_boot": 4000}}
    for key in ("dev19_json", "probes_json"):
        if paths[key].exists():
            payload[key.replace("_json", "")] = json.loads(paths[key].read_text(encoding="utf-8"))
    for suite in ("archive118", "holdout131"):
        csv = paths[f"{suite}_csv"]
        if not csv.exists():
            raise FileNotFoundError(f"{csv} missing: run --phase {suite} first.")
        df, loaded = _load_with_refs(suite, csv)
        cov = df[df["rule"] == "cal0.005"].groupby("model")["stream"].nunique().to_dict()
        if any(cov.get(a, 0) != SUITE_N[suite] for a in FROZEN_ARMS):
            print(f"[WARN] {suite} incomplete coverage for frozen arms: {{a: cov.get(a, 0) for a in FROZEN_ARMS}}", flush=True)
        payload[suite] = {"meta": {"loaded_refs": loaded, "models_n_streams_cal005": cov}}
        payload[suite].update(_summarize_frame(df, [BASE], suite.upper(), HOLD_GROUPS if suite == "holdout131" else None))
        del df
        gc.collect()
    atomic_write_json(payload, paths["summary_json"])
    print(f"\nSaved frozen summary JSON -> {paths['summary_json']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", required=True, choices=("dev19_freeze", "probes", "archive118", "holdout131", "summarize", "all"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None, help="Smoke mode: first N streams, writes *_smoke outputs.")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds, resume, paths = tuple(int(s) for s in args.seeds), not args.no_resume, _paths(args.max_streams is not None)
    phases = ("dev19_freeze", "probes", "archive118", "holdout131", "summarize") if args.phase == "all" else (args.phase,)
    for ph in phases:
        if ph == "dev19_freeze":
            phase_dev19(paths, seeds, device, resume, args.max_streams)
        elif ph == "probes":
            phase_probes(paths, seeds, device)
        elif ph in ("archive118", "holdout131"):
            run_suite(ph, FROZEN_ARMS, paths[f"{ph}_csv"], seeds, device, _load_frozen_mode(paths), resume, args.max_streams)
        else:
            phase_summarize(paths)


if __name__ == "__main__":
    main()
