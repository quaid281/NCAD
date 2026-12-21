#!/usr/bin/env python3
"""Strictly CPU-only Synthetic Long-Horizon + Dev-19 ablation & 3-seed Gem 1 confirmation.

Forces ``CUDA_VISIBLE_DEVICES=-1`` before importing torch and never touches Archive-118
or Holdout-131 ([INV-FROZEN-DEV-ONLY]).
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse, gc, json, math, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import src.models BEFORE scripts.tnnls_revision / src.scoring.
from src.data.data_loader import DataLoader
from src.models.invariant_attractor import (
    DEFAULT_WIN_LEN,
    GaugeSubspaceLevel,
    QuotientGaussianControl,
    QuotientScoreAttractor,
    TwoTimescaleInvariantFusion,
    local_galilean_multilag_residual,
)

from scripts.run_fluid_v2_dev19_bakeoff import FairZeroParamControls, _paired_tests, _record_scores, _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import CONTROL as CONTROL_NAME, GalileanScorer
from scripts.run_laminar_paired_benchmarks import S, W, _standardize_arrays, load_stream
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_json, load_streams_19
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

CPU = torch.device("cpu")
MAX_TR_WIN = 1536
OUT_JSON = ROOT / "reports" / "invariant_attractor_dev19_ablation.json"
OUT_3SEED_JSON = ROOT / "reports" / "invariant_attractor_dev19_3seed.json"
DEV19_REF_JSON = ROOT / "reports" / "galilean_ljepa_dev19.json"
DEV19_REF_CSV = ROOT / "reports" / "galilean_ljepa_dev19.csv"
FLUID_V2_CSV = ROOT / "reports" / "fluid_v2_dev19.csv"
METRIC_COLS = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "pr_auc", "event_recall",
    "er_excess_perm", "f1", "hold_fpr", "test_fpr", "n_params", "seed_time_s",
)
PAIR_METRICS = METRIC_COLS[:-2]
FMT = lambda x: f"{x:.4f}" if isinstance(x, float) and math.isfinite(x) else str(x)  # noqa: E731


def _make_tr64_windows(train: np.ndarray) -> np.ndarray:
    """Extract strictly X_fit W=64 training windows matching `_split_nominal_5block_post`."""
    n_tot = len(train)
    n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))
    tr_s = _standardize_arrays(train[:n_fit])[0]
    step = max(1, (len(tr_s) - DEFAULT_WIN_LEN) // MAX_TR_WIN)
    tr64 = DataLoader.create_windows(tr_s, DEFAULT_WIN_LEN, step=step, copy=False)
    if len(tr64) > MAX_TR_WIN:
        tr64 = tr64[np.linspace(0, len(tr64) - 1, MAX_TR_WIN, dtype=int)]
    return np.ascontiguousarray(tr64, dtype=np.float32)


class AttractorArmBundle:
    """Fits Gem 1 (+ optional Gems 2-3 & controls) once per (stream, seed) on CPU."""

    def __init__(
        self, tr64: np.ndarray, sp: dict[str, Any], k_ch: int, seed: int,
        *, gem1_only: bool = False, include_gljepa: bool = False,
    ) -> None:
        self.gem1_only = bool(gem1_only)
        self.times: dict[str, float] = {}
        self.params: dict[str, int] = {}
        val64 = np.ascontiguousarray(sp["val_mon_w"][:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)
        q64 = np.ascontiguousarray(sp["post_w"][sp["q_start"] : sp["q_end"], -DEFAULT_WIN_LEN:, :], dtype=np.float32)

        t0 = time.perf_counter()
        torch.manual_seed(int(seed))
        self.gem1 = QuotientScoreAttractor(input_dim=k_ch, win_len=DEFAULT_WIN_LEN).to(CPU)
        self.init_score_sd = {k: v.detach().cpu().clone() for k, v in self.gem1.score_net.state_dict().items()}
        self.gem1.fit_nominal(tr64, val64, seed=seed, vicreg_epochs=6, dsm_epochs=60)
        self.trained_score_sd = {k: v.detach().cpu().clone() for k, v in self.gem1.score_net.state_dict().items()}
        z_tr1 = self.gem1.encode_windows(tr64)
        dt1 = time.perf_counter() - t0
        self.ctrl_gauss = QuotientGaussianControl().fit_latents(z_tr1)
        self.times["Gem1_QuotientScoreAttractor"] = self.times["Control_QuotientGaussian"] = self.times["Gem1_Untrained_DSM"] = dt1
        self.params["Gem1_QuotientScoreAttractor"] = self.params["Gem1_Untrained_DSM"] = self.gem1.n_params
        self.params["Control_QuotientGaussian"] = self.gem1.encoder_params

        t0 = time.perf_counter()
        torch.manual_seed(int(seed))
        self.gem1_frozen = QuotientScoreAttractor(input_dim=k_ch, win_len=DEFAULT_WIN_LEN).to(CPU)
        self.gem1_frozen.fit_nominal(tr64, val64, seed=seed, vicreg_epochs=0, dsm_epochs=60)
        dt_f = time.perf_counter() - t0
        self.times["Gem1_FrozenEnc"] = dt_f
        self.params["Gem1_FrozenEnc"] = self.gem1_frozen.n_params
        if self.gem1_only:
            return

        self.ctrl_gauss_f = QuotientGaussianControl().fit_latents(self.gem1_frozen.encode_windows(tr64))
        self.times["Control_QuotientGaussian_FrozenEnc"], self.params["Control_QuotientGaussian_FrozenEnc"] = dt_f, self.gem1_frozen.encoder_params
        t0 = time.perf_counter()
        self.gem2 = GaugeSubspaceLevel(win_len=DEFAULT_WIN_LEN).fit(tr64, q64)
        self.times["Gem2_GaugeSubspaceLevel"], self.params["Gem2_GaugeSubspaceLevel"] = time.perf_counter() - t0, 0
        t0 = time.perf_counter()
        _, self.local_scale = local_galilean_multilag_residual(tr64)
        self.times["Local_GalileanMultiLag"], self.params["Local_GalileanMultiLag"] = time.perf_counter() - t0, 0

        q_g1 = self.gem1.score_latents(self.gem1.encode_windows(q64)).detach().numpy().astype(np.float32)
        q_g2 = self.gem2.score_windows(q64)
        q_loc, _ = local_galilean_multilag_residual(q64, scale_rms=self.local_scale)
        self.fus_max = TwoTimescaleInvariantFusion(mode="max").fit({"g1": q_g1, "g2": q_g2})
        self.fus_rms = TwoTimescaleInvariantFusion(mode="rms").fit({"g1": q_g1, "g2": q_g2})
        self.fus_loc = TwoTimescaleInvariantFusion(mode="max").fit({"loc": q_loc, "g1": q_g1, "g2": q_g2})
        t_g12 = dt1 + self.times["Gem2_GaugeSubspaceLevel"]
        for k, tv in (("Gem3_Fusion_G1_G2_Max", t_g12), ("Gem3_Fusion_G1_G2_RMS", t_g12), ("Gem3_Fusion_Local_G1_G2_Max", t_g12 + self.times["Local_GalileanMultiLag"])):
            self.params[k], self.times[k] = self.gem1.n_params, tv

        self.gljepa: GalileanScorer | None = None
        if include_gljepa:
            t0 = time.perf_counter()
            self.gljepa = GalileanScorer(sp, k_ch, seed, CPU, target_mode="prefix", trained=False)
            dt_gl = time.perf_counter() - t0
            q_gl = self.gljepa.score_windows(sp["post_w"][sp["q_start"] : sp["q_end"]])
            self.fus_gl = TwoTimescaleInvariantFusion(mode="max").fit({"gl": q_gl, "g1": q_g1, "g2": q_g2})
            self.params["Ref_GalileanLJEPA_Rand"], self.times["Ref_GalileanLJEPA_Rand"] = self.gljepa.n_params, dt_gl
            self.params["Gem3_Fusion_GLJEPA_G1_G2_Max"] = self.gljepa.n_params + self.gem1.n_params
            self.times["Gem3_Fusion_GLJEPA_G1_G2_Max"] = dt_gl + t_g12

    def score_all(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        w64 = np.ascontiguousarray(windows[:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)
        z1, zf = self.gem1.encode_windows(w64), self.gem1_frozen.encode_windows(w64)
        self.gem1.score_net.load_state_dict(self.trained_score_sd)
        s_g1 = self.gem1.score_latents(z1).detach().numpy().astype(np.float32)
        self.gem1.score_net.load_state_dict(self.init_score_sd)
        with torch.inference_mode():
            s_untr = self.gem1.score_latents(z1).detach().numpy().astype(np.float32)
        self.gem1.score_net.load_state_dict(self.trained_score_sd)
        s_froz = self.gem1_frozen.score_latents(zf).detach().numpy().astype(np.float32)
        out = {
            "Gem1_QuotientScoreAttractor": s_g1,
            "Control_QuotientGaussian": self.ctrl_gauss.score_latents(z1),
            "Gem1_Untrained_DSM": s_untr,
            "Gem1_FrozenEnc": s_froz,
        }
        if self.gem1_only:
            return out
        s_g2 = self.gem2.score_windows(w64)
        s_loc, _ = local_galilean_multilag_residual(w64, scale_rms=self.local_scale)
        out.update({
            "Control_QuotientGaussian_FrozenEnc": self.ctrl_gauss_f.score_latents(zf),
            "Gem2_GaugeSubspaceLevel": s_g2, "Local_GalileanMultiLag": s_loc,
            "Gem3_Fusion_G1_G2_Max": self.fus_max.fuse({"g1": s_g1, "g2": s_g2}),
            "Gem3_Fusion_G1_G2_RMS": self.fus_rms.fuse({"g1": s_g1, "g2": s_g2}),
            "Gem3_Fusion_Local_G1_G2_Max": self.fus_loc.fuse({"loc": s_loc, "g1": s_g1, "g2": s_g2}),
        })
        if self.gljepa is not None:
            s_gl = self.gljepa.score_windows(windows)
            out["Ref_GalileanLJEPA_Rand"] = s_gl
            out["Gem3_Fusion_GLJEPA_G1_G2_Max"] = self.fus_gl.fuse({"gl": s_gl, "g1": s_g1, "g2": s_g2})
        return out


def _synth_scenarios(seed: int, pre_sc: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    x1, y1 = generate_nominal_telemetry(3500, seed=seed * 100 + 11), np.zeros(3500, dtype=np.int64)
    for ep, t0 in enumerate((600, 1200, 1800, 2400, 3000)):
        x1[t0 : t0 + 12, [(2 * ep + j) % K_CHANNELS for j in range(3)]] += 5.0
        y1[t0 : t0 + 12] = 1
    x2, y2 = generate_nominal_telemetry(4800, seed=seed * 100 + 33), np.zeros(4800, dtype=np.int64)
    for ep, t0 in enumerate((600, 2000, 3400)):
        c = (ep * 3) % K_CHANNELS
        x2[t0 : t0 + 800, c] += float(5.0 * pre_sc[c])
        y2[t0 : t0 + 800] = 1
    x3, y3 = generate_nominal_telemetry(4800, seed=seed * 100 + 22), np.zeros(4800, dtype=np.int64)
    for ep, t0 in enumerate((600, 2000, 3400)):
        x3[t0 : t0 + 800] = np.roll(generate_nominal_telemetry(1600, seed=seed * 100 + 50 + ep)[::2], 1, axis=1)
        y3[t0 : t0 + 800] = 1
    return [("A1_impulse_12", x1, y1), ("A2_single_ch_dc_800", x2, y2), ("A3_freq_shift_800", x3, y3)]


def run_part_a_synthetic(seeds: tuple[int, ...]) -> dict[str, Any]:
    """Part A: Long-Horizon Synthetic Stress Suite (K=9, 3 seeds, strictly CPU)."""
    a_rows, b_rows, t0 = [], [], time.perf_counter()
    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        sp = _split_nominal_5block_post(train, generate_nominal_telemetry(W + 64, seed=sd * 100 + 2))
        n_fit = (len(train) - int(len(train) * 0.35)) - max(416, int(len(train) * 0.22))
        sd_tr = train[:n_fit].astype(np.float64).std(0)
        pre_sc = np.where(sd_tr < 1e-8, 1.0, np.maximum(sd_tr, 0.01))
        bundle = AttractorArmBundle(_make_tr64_windows(train), sp, K_CHANNELS, sd, include_gljepa=True)
        va_all = bundle.score_all(sp["post_w"][int(sp["offset_va"]) :])
        cal = {}
        for arm, vs_w in va_all.items():
            v_s, _, _ = _series((vs_w, vs_w[:1]), sp["len_va"], W, "trailing")
            h = len(v_s) // 2
            cal[arm] = (v_s[:h], v_s[h + S :], float(_rate_threshold(v_s[:h], 0.005)))

        for sc_name, x_te, y_te in _synth_scenarios(sd, pre_sc):
            for arm, te_s in bundle.score_all(_split_nominal_5block_post(train, x_te)["te_w"]).items():
                _, t_s, tm = _series((te_s[:1], te_s), W, len(x_te), "trailing")
                y_tl, segs = y_te[tm], _fast_segs(y_te[tm])
                c_, h_, tau = cal[arm]
                ratio = lambda lst: float(sum(u for u, _ in lst) / sum(v for _, v in lst)) if sum(v for _, v in lst) else float("nan")  # noqa: E731
                meta = {
                    "scenario": sc_name, "seed": int(sd), "n_params": bundle.params[arm],
                    "onset_er_cal005": float(np.mean([float(np.any(t_s[a : min(b, a + S)] > tau)) for a, b in segs])),
                    "onset_recall_0_64_cal005": ratio([(int(np.sum(t_s[a : min(b, a + S)] > tau)), max(0, min(b, a + S) - a)) for a, b in segs]),
                    "plateau_recall_320_800_cal005": ratio([(int(np.sum(t_s[a + W : b] > tau)), max(0, b - (a + W))) for a, b in segs]),
                }
                eval_curve_and_rules(meta, arm, c_, h_, t_s, y_tl, segs, int(sd), a_rows, include_spot=True)

        x_nom = generate_nominal_telemetry(3000, seed=sd * 100 + 66)
        shifts = [("B1_common_drift_15s", (15.0 * pre_sc).astype(np.float32))]
        if bundle.gem2.drift_basis_ is not None and bundle.gem2.rank_ >= 2:
            v_sub = bundle.gem2.drift_basis_[:, 1]
            shifts.append(("B1_subspace_drift_15s", (15.0 * (v_sub / max(float(np.linalg.norm(v_sub)), 1e-12)) * math.sqrt(K_CHANNELS) * pre_sc).astype(np.float32)))
        base_all = bundle.score_all(_split_nominal_5block_post(train, x_nom)["te_w"])
        for b_name, delta in shifts:
            sh_all = bundle.score_all(_split_nominal_5block_post(train, x_nom + delta[None, :])["te_w"])
            for arm in base_all:
                tau = cal[arm][2]
                _, s0, _ = _series((base_all[arm][:1], base_all[arm]), W, len(x_nom), "trailing")
                _, s1, _ = _series((sh_all[arm][:1], sh_all[arm]), W, len(x_nom), "trailing")
                f0, f1 = float(np.mean(s0 > tau)), float(np.mean(s1 > tau))
                b_rows.append({"probe": b_name, "seed": int(sd), "model": arm, "fpr_nominal": f0, "fpr_shifted": f1,
                               "delta_fpr_pp": 100.0 * (f1 - f0), "max_abs_diff": float(np.max(np.abs(s0 - s1)))})
        print(f"[PART-A] seed={sd} done ({time.perf_counter() - t0:.1f}s)", flush=True)
        del bundle
        gc.collect()

    df_a, df_b = pd.DataFrame(a_rows), pd.DataFrame(b_rows)
    a_cols = ["event_recall", "onset_er_cal005", "onset_recall_0_64_cal005", "plateau_recall_320_800_cal005",
              "f1", "pr_auc", "pauc_er_05", "test_fpr", "hold_fpr", "n_params"]
    spot_pr = df_a[df_a["rule"] == "SPOT"][["scenario", "seed", "model", "pr_auc"]]
    out_a = {
        r: df_a[df_a["rule"] == r].drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["scenario", "seed", "model"], how="left")
        .groupby(["scenario", "model"], as_index=False)[[c for c in a_cols if c in df_a]].mean().to_dict("records")
        for r in ("cal0.005", "SPOT")
    }
    g_b = df_b.groupby(["probe", "model"], as_index=False)[["fpr_nominal", "fpr_shifted", "delta_fpr_pp", "max_abs_diff"]].mean()
    return {"elapsed_s": round(time.perf_counter() - t0, 2), "probe_a": out_a, "probe_b": g_b.to_dict("records")}


def verify_dev19_harness_parity() -> dict[str, Any]:
    """Verify exact 0.00 mismatch on all 19 Dev-19 streams against frozen Galilean-JEPA references."""
    ref_json = json.loads(DEV19_REF_JSON.read_text(encoding="utf-8"))
    ref_g = pd.read_csv(DEV19_REF_CSV, dtype={"dataset": str, "channel": str})
    ref_g["stream"] = ref_g["dataset"] + ":" + ref_g["channel"]
    g_tbl = _stream_rule_table(ref_g, "cal0.005").groupby("model")[["pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr"]].mean()
    j_pre = ref_json["freeze"]["prefix"]
    csv_vs_json = float(max(abs(float(g_tbl.loc["Galilean_LJEPA_Prefix", k]) - float(j_pre[k])) for k in j_pre))
    if csv_vs_json > 1e-12:
        raise AssertionError(f"galilean_ljepa_dev19.csv vs JSON mismatch: {csv_vs_json:.2e}")

    ref_c = pd.read_csv(FLUID_V2_CSV, dtype={"dataset": str, "channel": str})
    ref_c = ref_c[(ref_c["model"] == CONTROL_NAME) & (ref_c["seed"] == 42)].copy()
    ref_c["stream"] = ref_c["dataset"] + ":" + ref_c["channel"]
    rows: list[dict[str, Any]] = []
    tr64_std_err = 0.0
    for ds, ch in load_streams_19():
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = _make_tr64_windows(train)
        tr64_std_err = max(tr64_std_err, float(np.max(np.abs(tr64[0] - sp["tr_w"][0, :DEFAULT_WIN_LEN]))))
        ctrl = FairZeroParamControls(device=CPU).fit(sp["tr_w"])
        va_s = ctrl.score_windows(sp["post_w"][int(sp["offset_va"]) :])[CONTROL_NAME]
        te_s = ctrl.score_windows(sp["te_w"])[CONTROL_NAME]
        _record_scores(CONTROL_NAME, va_s, te_s, sp, ds, ch, int(train.shape[1]), int(len(train)), 42, 0, 0.0, y, {}, rows)

    df_new = pd.DataFrame(rows)
    df_new["stream"] = df_new["dataset"] + ":" + df_new["channel"]
    m = df_new.merge(ref_c, on=["stream", "rule"], suffixes=("_new", "_ref"))
    diffs: dict[str, dict[str, float]] = {}
    for rule in ("cal0.005", "SPOT"):
        sub = m[m["rule"] == rule]
        diffs[rule] = {}
        for col in PAIR_METRICS:
            ok = sub[f"{col}_new"].notna() & sub[f"{col}_ref"].notna()
            if ok.any():
                d = float(np.max(np.abs(sub.loc[ok, f"{col}_new"] - sub.loc[ok, f"{col}_ref"])))
                diffs[rule][col] = d
                tol = 1.5e-2 if col == "exact_pauc_05" else (1e-3 if col == "pr_auc" else 1e-5)
                if d > tol:
                    raise AssertionError(f"Harness parity mismatch on {rule}/{col}: {d:.3e} > {tol:.1e}")
    core_max = max(v for d in diffs.values() for k, v in d.items() if k != "exact_pauc_05")
    print(f"[PARITY] PASS (19/19 streams): CSV-vs-JSON={csv_vs_json:.2e}, tr64_std={tr64_std_err:.2e}, core_max_diff={core_max:.2e}, exact_pauc_max_diff={diffs['cal0.005'].get('exact_pauc_05', 0.0):.2e}", flush=True)
    return {
        "n_streams_checked": 19, "gljepa_csv_vs_json_max_err": csv_vs_json,
        "tr64_vs_5block_std_max_err": tr64_std_err, "control_parity_max_abs_diff": diffs, "passed": True,
    }


def run_dev19(seeds: tuple[int, ...], *, gem1_only: bool = False, include_gljepa: bool = False) -> dict[str, Any]:
    """Run Dev-19 (n=19) strictly CPU-only (full 9-arm or 4-arm Gem 1 confirmation + paired stats)."""
    parity = verify_dev19_harness_parity() if gem1_only else None
    streams, rows, t0 = load_streams_19(), [], time.perf_counter()
    tag = "GEM1-3SEED" if gem1_only else "DEV-19"
    for idx, (ds, ch) in enumerate(streams, start=1):
        train, test, y = load_stream(ds, ch)
        sp, tr64, k_ch, t_nom = _split_nominal_5block_post(train, test), _make_tr64_windows(train), int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        va_w = sp["post_w"][int(sp["offset_va"]) :]
        for sd in seeds:
            bundle = AttractorArmBundle(tr64, sp, k_ch, sd, gem1_only=gem1_only, include_gljepa=include_gljepa)
            va_all, te_all = bundle.score_all(va_w), bundle.score_all(sp["te_w"])
            for arm in va_all:
                _record_scores(arm, va_all[arm], te_all[arm], sp, ds, ch, k_ch, t_nom, sd, bundle.params[arm], bundle.times[arm], y, cache, rows)
            del bundle, va_all, te_all
        del sp, tr64, y, cache
        gc.collect()
        print(f"[{tag} {idx:2d}/{len(streams)}] {ds}:{ch:15s} K={k_ch:2d} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_new = pd.DataFrame(rows)
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    if gem1_only:
        ref_g = pd.read_csv(DEV19_REF_CSV, dtype={"dataset": str, "channel": str})
        ref_g["stream"] = ref_g["dataset"].astype(str) + ":" + ref_g["channel"].astype(str)
        df_all = pd.concat([df_new, ref_g[ref_g["model"].isin(["Galilean_LJEPA_Prefix", "Galilean_LJEPA_Untrained_Rand"])]], ignore_index=True)
    else:
        df_all = df_new

    out: dict[str, Any] = {"elapsed_s": round(time.perf_counter() - t0, 2), "seeds": list(seeds), "rules": {}, "per_seed": {}, "per_dataset": {}, "contrasts": {}}
    if parity is not None:
        out["parity"] = parity
    comps = ["Galilean_LJEPA_Prefix", "Galilean_LJEPA_Untrained_Rand", "Control_QuotientGaussian", "Gem1_FrozenEnc", "Gem1_Untrained_DSM"]
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df_all, rule)
        tbl = s_avg.groupby("model", as_index=False)[[c for c in METRIC_COLS if c in s_avg.columns]].mean().sort_values("pauc_er_05", ascending=False)
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        out["rules"][rule] = tbl.to_dict("records")
        out["per_seed"][rule] = df_new[df_new["rule"] == rule].groupby(["model", "seed"], as_index=False)[["pauc_er_05", "pauc_er_01", "event_recall", "test_fpr"]].mean().to_dict("records")
        out["per_dataset"][rule] = s_avg.groupby(["dataset", "model"], as_index=False)[["pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "test_fpr"]].mean().to_dict("records")
        show = ["model", "n_streams", "pauc_er_05", "pauc_er_01", "exact_pauc_05", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "n_params"]
        print(f"\n=== {tag} ({rule}, seeds={list(seeds)}) ===\n{tbl[show].to_string(index=False, float_format=FMT)}")
        if gem1_only:
            out["contrasts"][rule] = _paired_tests(s_avg, ["Gem1_QuotientScoreAttractor"], {"Gem1_QuotientScoreAttractor": comps}, metrics=PAIR_METRICS)
            cdf = pd.DataFrame(out["contrasts"][rule])
            cshow = ["comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon"]
            print(f"\n=== PAIRED CONTRASTS vs Gem1 ({rule}) ===\n{cdf[cdf['metric'].isin(['pauc_er_05','pauc_er_01','exact_pauc_05','pr_auc','event_recall','er_excess_perm','test_fpr'])][cshow].to_string(index=False, float_format=FMT)}")
    return out


def main() -> None:
    if torch.cuda.is_available():
        raise RuntimeError("GPU must remain hidden! Run with CUDA_VISIBLE_DEVICES=-1.")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("a", "b", "all", "gem1_3seed"), default="all")
    ap.add_argument("--seeds-a", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--seeds-b", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--include-gljepa-dev19", action="store_true")
    args = ap.parse_args()

    meta = {"device": "cpu", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "win_len": DEFAULT_WIN_LEN, "cpu_count": os.cpu_count()}
    if args.part == "gem1_3seed":
        res = {"meta": meta, **run_dev19(tuple(int(s) for s in args.seeds_b), gem1_only=True)}
        atomic_write_json(res, OUT_3SEED_JSON)
        print(f"\nSaved atomic 3-seed confirmation JSON -> {OUT_3SEED_JSON}", flush=True)
        return
    payload: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    payload["meta"] = meta
    if args.part in ("a", "all"):
        payload["part_a_synthetic"] = run_part_a_synthetic(tuple(int(s) for s in args.seeds_a))
        atomic_write_json(payload, OUT_JSON)
    if args.part in ("b", "all"):
        payload["part_b_dev19"] = run_dev19(tuple(int(s) for s in args.seeds_b), gem1_only=False, include_gljepa=bool(args.include_gljepa_dev19))
        atomic_write_json(payload, OUT_JSON)
    print(f"\nSaved atomic ablation JSON -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
