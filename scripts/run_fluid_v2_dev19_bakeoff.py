#!/usr/bin/env python3
"""Dev-19 Bake-Off & Brutally Honest Fair-Controls Runner for Fluid V2 Candidates.

Evaluates 3 zero-parameter fair controls (`Unwhitened_MultiLagDiff_ZeroPred`,
`RidgeWhitened_MultiLagDiff_ZeroPred`, `CausalTwoSided_ZeroPred`) and 3 Fluid V2
candidates (`MoriZwanzigGLE`, `KoopmanIMEX`, `GenericFlowAD`) plus their knockout
ablations STRICTLY on Dev-19 (`n=19`, seeds `{42, 123, 456}`) under `[INV-FROZEN-DEV-ONLY]`.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS,
    TRAIL_LEN,
    _stride_cap,
    compute_safe_scaler,
    rms_norm,
    slice_trailing,
)

try:
    import src.models.fluid_v2 as fluid_v2
except ModuleNotFoundError:
    fluid_v2 = None  # type: ignore[assignment]

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci, _cluster_stats, _dataset_breakdown
from scripts.run_laminar_paired_benchmarks import S, W, load_stream
from scripts.tnnls_revision.common_eval import (
    _series,
    atomic_write_csv,
    atomic_write_json,
    load_streams_19,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT: tuple[int, ...] = (42, 123, 456)
LAGS_DEFAULT: tuple[int, ...] = (1, 4, 16)
TWO_SIDED_EPS_VAR: float = 0.01
TWO_SIDED_Q_SCALE: float = 95.0
SMOKE_MAX_TIME_S: float = 15.0
SMOKE_MAX_PARAMS: int = 150_000
SMOKE_MAX_SHIFT_ERR: float = 1e-5

ZERO_PARAM_CONTROLS: tuple[str, ...] = (
    "Unwhitened_MultiLagDiff_ZeroPred",
    "RidgeWhitened_MultiLagDiff_ZeroPred",
    "CausalTwoSided_ZeroPred",
)
CANDIDATE_ABLATIONS: dict[str, tuple[str, ...]] = {
    "MoriZwanzigGLE": ("full", "no_memory", "plain_mlp", "zero_pred"),
    "KoopmanIMEX": ("full", "no_strang_imex", "plain_mlp", "zero_pred"),
    "GenericFlowAD": ("full", "no_degeneracy", "no_kinetic", "plain_mlp", "zero_pred"),
}
CANDIDATE_NAMES: tuple[str, ...] = tuple(CANDIDATE_ABLATIONS.keys())
REF_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reports/fluid_sota_dev19.csv", ("FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel")),
    (
        "reports/option_a_dev19.csv",
        ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"),
    ),
    ("reports/fluid_ad_v4_dev19_ablation.csv", ("SpectralNS_ShockOnly",)),
    ("reports/candidates_dev19_bakeoff.csv", ("TimesNet", "CATCH")),
)
EXTERNAL_COMPARATORS: tuple[str, ...] = (
    "FluidFlow_RelTrans",
    "FluidFlow_ZCA_Softmax",
    "FluidFlow_RePanel",
    "Unwhitened_MultiLagDiff_ZeroPred",
    "RidgeWhitened_MultiLagDiff_ZeroPred",
    "CausalTwoSided_ZeroPred",
    "Centered_MultiLagDiff_ZeroPred",
    "Centered_AE",
    "Centered_BrenierFlow",
    "Centered_HelmholtzFluid",
    "SpectralNS_ShockOnly",
    "TimesNet",
    "CATCH",
)
SUMMARY_METRIC_COLS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01",
    "pr_auc", "event_recall", "er_excess_perm", "f1", "precision", "recall",
    "hold_fpr", "test_fpr", "fa_ep_1k_test", "n_params", "seed_time_s",
)
CONTRAST_METRICS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01",
    "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr",
)


def _canonical_arm_name(model_name: str, ablation: str) -> str:
    return model_name if ablation == "full" else f"{model_name}_{ablation}"


def _active_lags(s_len: int, lags: tuple[int, ...] = LAGS_DEFAULT) -> tuple[int, ...]:
    valid = tuple(d for d in lags if d < s_len)
    return valid if valid else (1,)


def _get_v2_runners() -> dict[str, Callable[..., tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]]]:
    if fluid_v2 is None:
        raise RuntimeError(
            "`src.models.fluid_v2` is not yet available. Create `src/models/fluid_v2/__init__.py` "
            "or run with `--mode controls`."
        )
    if hasattr(fluid_v2, "FLUID_V2_RUNNERS"):
        return dict(fluid_v2.FLUID_V2_RUNNERS)
    return {
        "MoriZwanzigGLE": fluid_v2.fit_and_score_mori_zwanzig,
        "KoopmanIMEX": fluid_v2.fit_and_score_koopman_imex,
        "GenericFlowAD": fluid_v2.fit_and_score_generic_flow,
    }


class FairZeroParamControls:
    """Three strictly X_fit-fitted, +15 sigma shift-invariant, 0-parameter Dev-19 controls."""

    def __init__(self, device: torch.device, batch_size: int = 2048) -> None:
        self.device = device
        self.batch_size = int(batch_size)
        self.lags: tuple[int, ...] = LAGS_DEFAULT
        self.mu64: torch.Tensor | None = None
        self.sd64: torch.Tensor | None = None
        self.lag_scalar_rms: torch.Tensor | None = None
        self.lag_ridge_scale: torch.Tensor | None = None
        self.mu_full: torch.Tensor | None = None
        self.sd_full: torch.Tensor | None = None
        self.med_ls: float = 0.0
        self.sc_ls: float = 1.0
        self.med_jp: float = 0.0
        self.sc_jp: float = 1.0

    @torch.inference_mode()
    def fit(self, tr_w: np.ndarray) -> "FairZeroParamControls":
        tr_full = np.ascontiguousarray(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), dtype=np.float32)
        tr64 = slice_trailing(tr_full, TRAIL_LEN)
        k_ch = int(tr64.shape[-1])
        self.lags = _active_lags(int(tr64.shape[1]), LAGS_DEFAULT)

        mu64_np, sd64_np = compute_safe_scaler(tr64)
        self.mu64 = torch.as_tensor(mu64_np, dtype=torch.float32, device=self.device).view(1, 1, k_ch)
        self.sd64 = torch.as_tensor(sd64_np, dtype=torch.float32, device=self.device).view(1, 1, k_ch)

        sum_sq = [torch.zeros(k_ch, device=self.device, dtype=torch.float64) for _ in self.lags]
        cnt = [0] * len(self.lags)
        for i in range(0, len(tr64), self.batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(tr64[i : i + self.batch_size])).to(self.device)
            x_osc = (xb - self.mu64) / self.sd64
            x_osc = x_osc - x_osc.mean(dim=1, keepdim=True)
            for li, d in enumerate(self.lags):
                tail_n = min(16, x_osc.shape[1] - d)
                rt = ((x_osc[:, d:, :] - x_osc[:, :-d, :]) / float(d))[:, -tail_n:, :].to(torch.float64)
                sum_sq[li] += torch.sum(rt ** 2, dim=(0, 1))
                cnt[li] += int(rt.shape[0] * rt.shape[1])

        scalar_rms_list, ridge_scale_list = [], []
        for li in range(len(self.lags)):
            var_c = sum_sq[li] / float(max(cnt[li], 1))
            mean_var = float(torch.mean(var_c).item())
            ridge_d = max(mean_var, 1e-6)
            scalar_rms_list.append(torch.full((1, 1, k_ch), math.sqrt(ridge_d), dtype=torch.float32, device=self.device))
            ridge_scale_list.append(torch.sqrt(var_c + ridge_d).to(torch.float32).view(1, 1, k_ch))
        self.lag_scalar_rms = torch.stack(scalar_rms_list, dim=0)
        self.lag_ridge_scale = torch.stack(ridge_scale_list, dim=0)

        mu_f_np, sd_f_np = compute_safe_scaler(tr_full)
        self.mu_full = torch.as_tensor(mu_f_np, dtype=torch.float32, device=self.device).view(1, 1, k_ch)
        self.sd_full = torch.as_tensor(sd_f_np, dtype=torch.float32, device=self.device).view(1, 1, k_ch)
        ls_raw, jp_raw = self._raw_two_sided(tr_full)
        ls64, jp64 = ls_raw.astype(np.float64), jp_raw.astype(np.float64)
        self.med_ls = float(np.median(ls64))
        self.sc_ls = float(max(np.percentile(ls64, TWO_SIDED_Q_SCALE) - self.med_ls, 1e-4))
        self.med_jp = float(np.median(jp64))
        self.sc_jp = float(max(np.percentile(jp64, TWO_SIDED_Q_SCALE) - self.med_jp, 1e-4))
        return self

    @torch.inference_mode()
    def _raw_two_sided(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.mu_full is not None and self.sd_full is not None
        if len(windows) == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        ls_buf, jp_buf = [], []
        w_len = int(windows.shape[1])
        s_tgt = min(S, max(1, w_len // 4)) if w_len <= S else S
        c_len = max(1, w_len - s_tgt)
        for i in range(0, len(windows), self.batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + self.batch_size], dtype=np.float32)).to(self.device)
            x = (xb - self.mu_full) / self.sd_full
            ctx, tgt = x[:, :c_len, :], x[:, c_len:, :]
            mu_ctx = ctx.mean(dim=1, keepdim=True)
            ctx_c = ctx - mu_ctx
            tgt_c = tgt - mu_ctx
            tgt_loc = tgt - tgt.mean(dim=1, keepdim=True)
            std_ctx = torch.sqrt(torch.mean(ctx_c ** 2, dim=1) + TWO_SIDED_EPS_VAR)
            std_tgt = torch.sqrt(torch.mean(tgt_loc ** 2, dim=1) + TWO_SIDED_EPS_VAR)
            log_ratio = torch.abs(torch.log(std_tgt / std_ctx))
            ls_buf.append(rms_norm(log_ratio, dim=-1).cpu().numpy().astype(np.float32))
            jp_buf.append(rms_norm(tgt_c, dim=-1).mean(dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(ls_buf, axis=0), np.concatenate(jp_buf, axis=0)

    @torch.inference_mode()
    def score_windows(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        assert self.mu64 is not None and self.sd64 is not None
        assert self.lag_scalar_rms is not None and self.lag_ridge_scale is not None
        if len(windows) == 0:
            return {m: np.empty(0, dtype=np.float32) for m in ZERO_PARAM_CONTROLS}
        w64 = slice_trailing(windows, TRAIL_LEN)
        unw_buf, rdg_buf = [], []
        for i in range(0, len(w64), self.batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(w64[i : i + self.batch_size])).to(self.device)
            x_osc = (xb - self.mu64) / self.sd64
            x_osc = x_osc - x_osc.mean(dim=1, keepdim=True)
            unw_parts, rdg_parts = [], []
            for li, d in enumerate(self.lags):
                r_d = (x_osc[:, d:, :] - x_osc[:, :-d, :]) / float(d)
                t_tail = min(4, r_d.shape[1])
                unw_parts.append(rms_norm(r_d / self.lag_scalar_rms[li], dim=-1)[:, -t_tail:].mean(dim=1))
                rdg_parts.append(rms_norm(r_d / self.lag_ridge_scale[li], dim=-1)[:, -t_tail:].mean(dim=1))
            unw_buf.append(torch.stack(unw_parts, dim=0).mean(dim=0).cpu().numpy().astype(np.float32))
            rdg_buf.append(torch.stack(rdg_parts, dim=0).mean(dim=0).cpu().numpy().astype(np.float32))

        ls_raw, jp_raw = self._raw_two_sided(windows)
        z_ls = (ls_raw.astype(np.float64) - self.med_ls) / self.sc_ls
        z_jp = (jp_raw.astype(np.float64) - self.med_jp) / self.sc_jp
        two_sided = np.maximum(z_ls, z_jp).astype(np.float32)
        return {
            "Unwhitened_MultiLagDiff_ZeroPred": np.concatenate(unw_buf, axis=0),
            "RidgeWhitened_MultiLagDiff_ZeroPred": np.concatenate(rdg_buf, axis=0),
            "CausalTwoSided_ZeroPred": two_sided,
        }


def _record_scores(
    model_name: str,
    va_scores: np.ndarray,
    te_scores: np.ndarray,
    sp: dict[str, Any],
    ds: str,
    ch: str,
    k_ch: int,
    t_nom: int,
    sd: int,
    n_params: int,
    seed_dt: float,
    y: np.ndarray,
    cache: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    va_arr = np.asarray(va_scores, dtype=np.float32).reshape(-1)
    te_arr = np.asarray(te_scores, dtype=np.float32).reshape(-1)
    exp_va = int(len(sp["post_w"][int(sp["offset_va"]) :]))
    exp_te = int(len(sp["te_w"]))
    if len(va_arr) != exp_va or len(te_arr) != exp_te:
        raise RuntimeError(
            f"Score length mismatch for {model_name} on {ds}:{ch}: "
            f"got va={len(va_arr)} (exp {exp_va}), te={len(te_arr)} (exp {exp_te})."
        )
    if not (np.all(np.isfinite(va_arr)) and np.all(np.isfinite(te_arr))):
        raise RuntimeError(f"Non-finite anomaly scores for {model_name} on {ds}:{ch} seed={sd}.")

    v_s, t_s, tm = _series((va_arr, te_arr), sp["len_va"], sp["len_test"], "trailing")
    h_s = len(v_s) // 2
    if "y_tl" not in cache:
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        cache["y_tl"] = y_tl
        cache["segs"] = segs
        cache["has_both"] = bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
    y_tl, segs = cache["y_tl"], cache["segs"]
    if cache["has_both"]:
        ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))
        ep05, ep01 = float(ep["exact_pauc_05"]), float(ep["exact_pauc_01"])
    else:
        ep05, ep01 = float("nan"), float("nan")

    meta = {
        "dataset": str(ds),
        "channel": str(ch),
        "k_channels": int(k_ch),
        "t_nom": int(t_nom),
        "seed": int(sd),
        "n_cal": float(len(sp["va_w"]) // 2),
        "n_params": int(n_params),
        "seed_time_s": float(seed_dt),
        "exact_pauc_05": ep05,
        "exact_pauc_01": ep01,
    }
    eval_curve_and_rules(meta, model_name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def _unpack_candidate_output(
    scores_dict: dict[str, tuple[np.ndarray, np.ndarray]],
    meta: dict[str, float],
    model_name: str,
    ablation: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    canon = _canonical_arm_name(model_name, ablation)
    if canon in scores_dict:
        va_s, te_s = scores_dict[canon]
    elif model_name in scores_dict:
        va_s, te_s = scores_dict[model_name]
    elif len(scores_dict) == 1:
        va_s, te_s = next(iter(scores_dict.values()))
    else:
        raise KeyError(
            f"Could not disambiguate score keys {list(scores_dict.keys())} for {model_name} (ablation={ablation})."
        )
    n_params = int(round(float(meta.get("n_params", meta.get("params", 0.0)))))
    return va_s, te_s, n_params


def run_smoke_test(models: tuple[str, ...], device: torch.device, include_candidates: bool = True) -> dict[str, Any]:
    """1-stream GPU smoke test verifying speed < 15s, params < 150k, zero NaNs, and +15 sigma shift invariance."""
    ds, ch = load_streams_19()[0]
    train, test, _ = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    k_ch = int(train.shape[1])
    va_w = sp["post_w"][int(sp["offset_va"]) :]
    rng = np.random.default_rng(42)
    off_het = (15.0 * rng.uniform(0.5, 2.0, size=(1, 1, k_ch))).astype(np.float32)

    n_probe = min(256, len(sp["te_w"]))
    te_base = np.ascontiguousarray(sp["te_w"][:n_probe], dtype=np.float32)
    te_probe = np.concatenate([te_base, te_base + off_het], axis=0)

    report: dict[str, Any] = {
        "stream": f"{ds}:{ch}",
        "k_channels": k_ch,
        "device": torch.cuda.get_device_name(0) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu",
        "controls": {},
        "candidates": {},
    }

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    ts_c = time.perf_counter()
    ctrl = FairZeroParamControls(device=device).fit(sp["tr_w"])
    va_ctrl = ctrl.score_windows(va_w)
    te_ctrl = ctrl.score_windows(sp["te_w"])
    pr_ctrl = ctrl.score_windows(te_probe)
    dt_c = float(time.perf_counter() - ts_c)
    for cname in ZERO_PARAM_CONTROLS:
        shift_err = float(np.max(np.abs(pr_ctrl[cname][:n_probe] - pr_ctrl[cname][n_probe:])))
        finite = bool(np.all(np.isfinite(va_ctrl[cname])) and np.all(np.isfinite(te_ctrl[cname])))
        report["controls"][cname] = {
            "n_params": 0,
            "time_s": dt_c / float(len(ZERO_PARAM_CONTROLS)),
            "shift15_max_diff": shift_err,
            "all_finite": finite,
            "va_len_ok": len(va_ctrl[cname]) == len(va_w),
            "te_len_ok": len(te_ctrl[cname]) == len(sp["te_w"]),
        }
        if not finite or shift_err > SMOKE_MAX_SHIFT_ERR:
            raise AssertionError(f"Control smoke failure for {cname}: finite={finite}, shift15={shift_err:.3e}")

    if include_candidates:
        runners = _get_v2_runners()
        for m in models:
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            ts = time.perf_counter()
            scores_dict, meta = runners[m](
                sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, 42, device, ablation="full"
            )
            dt = float(time.perf_counter() - ts)
            va_s, te_s, n_params = _unpack_candidate_output(scores_dict, meta, m, "full")

            # Shift-invariance check in one deterministic call (first half unshifted, second half +15 sigma)
            sp_probe = dict(sp)
            sp_probe["te_w"] = te_probe
            p_scores, _ = runners[m](
                sp["tr_w"], sp["val_mon_w"], sp["post_w"], te_probe, sp_probe, k_ch, 42, device, ablation="full"
            )
            _, te_p, _ = _unpack_candidate_output(p_scores, meta, m, "full")
            shift_err = float(np.max(np.abs(te_p[:n_probe] - te_p[n_probe:])))
            vram_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if (device.type == "cuda" and torch.cuda.is_available())
                else 0.0
            )
            finite = bool(np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s)) and np.all(np.isfinite(te_p)))
            rec = {
                "n_params": n_params,
                "time_s": dt,
                "peak_vram_mb": vram_mb,
                "shift15_max_diff": shift_err,
                "all_finite": finite,
                "va_len_ok": len(va_s) == len(va_w),
                "te_len_ok": len(te_s) == len(sp["te_w"]),
                "speed_ok": dt < SMOKE_MAX_TIME_S,
                "params_ok": n_params < SMOKE_MAX_PARAMS,
                "shift_ok": shift_err <= SMOKE_MAX_SHIFT_ERR,
            }
            report["candidates"][m] = rec
            print(
                f"[SMOKE] {m:16s} | params={n_params:6d} | time={dt:5.2f}s | peakVRAM={vram_mb:6.1f}MB | "
                f"shift15={shift_err:.2e} | finite={finite}",
                flush=True,
            )
            if not (rec["all_finite"] and rec["va_len_ok"] and rec["te_len_ok"] and rec["params_ok"] and rec["shift_ok"]):
                raise AssertionError(f"Candidate smoke contract violation for {m}: {rec}")
            gc.collect()

    print("\n=== SMOKE TEST SUMMARY ===")
    for k, v in report["controls"].items():
        print(f"  [CTRL] {k:36s} | params=0 | time={v['time_s']:.3f}s | shift15={v['shift15_max_diff']:.2e} | ok")
    for k, v in report["candidates"].items():
        flag = "OK" if v["speed_ok"] else "WARN(>15s)"
        print(
            f"  [CAND] {k:36s} | params={v['n_params']:6d} | time={v['time_s']:.2f}s ({flag}) | "
            f"peakVRAM={v['peak_vram_mb']:.0f}MB | shift15={v['shift15_max_diff']:.2e}"
        )
    return report


def run_dev19_bakeoff(
    run_controls: bool,
    candidate_jobs: list[tuple[str, str]],
    seeds: tuple[int, ...],
    out_csv: Path,
    resume: bool,
    device: torch.device,
) -> pd.DataFrame:
    """Run strictly Dev-19 (`n=19`, 3 seeds) serialized single-process evaluation with per-stream checkpointing."""
    streams = load_streams_19()
    if len(streams) != 19:
        raise RuntimeError(f"Expected exactly 19 Dev-19 streams, got {len(streams)}.")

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

    expected_models = (list(ZERO_PARAM_CONTROLS) if run_controls else []) + [
        _canonical_arm_name(m, ab) for m, ab in candidate_jobs
    ]
    runners = _get_v2_runners() if candidate_jobs else {}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), arm) in done for sd in seeds for arm in expected_models):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        va_w = sp["post_w"][int(sp["offset_va"]) :]
        cache: dict[str, Any] = {}

        if run_controls and any((str(ds), str(ch), int(sd), c) not in done for sd in seeds for c in ZERO_PARAM_CONTROLS):
            ts_c = time.perf_counter()
            ctrl = FairZeroParamControls(device=device).fit(sp["tr_w"])
            va_ctrl = ctrl.score_windows(va_w)
            te_ctrl = ctrl.score_windows(sp["te_w"])
            dt_c = float(time.perf_counter() - ts_c) / float(len(ZERO_PARAM_CONTROLS))
            for sd in seeds:
                for cname in ZERO_PARAM_CONTROLS:
                    if (str(ds), str(ch), int(sd), cname) not in done:
                        _record_scores(cname, va_ctrl[cname], te_ctrl[cname], sp, ds, ch, k_ch, t_nom, int(sd), 0, dt_c, y, cache, rows)
                        done.add((str(ds), str(ch), int(sd), cname))
            del ctrl, va_ctrl, te_ctrl

        for sd in seeds:
            for m, ab in candidate_jobs:
                arm = _canonical_arm_name(m, ab)
                if (str(ds), str(ch), int(sd), arm) in done:
                    continue
                ts = time.perf_counter()
                torch.manual_seed(int(sd))
                scores_dict, meta = runners[m](
                    sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, int(sd), device, ablation=ab
                )
                dt = float(time.perf_counter() - ts)
                va_s, te_s, n_params = _unpack_candidate_output(scores_dict, meta, m, ab)
                _record_scores(arm, va_s, te_s, sp, ds, ch, k_ch, t_nom, int(sd), n_params, dt, y, cache, rows)
                done.add((str(ds), str(ch), int(sd), arm))
                del scores_dict, meta, va_s, te_s

        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if (device.type == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        print(
            f"[FLUID-V2 D19 {idx:2d}/19] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)",
            flush=True,
        )

    return pd.DataFrame(rows)


def _stream_rule_table(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    sub = df[df["rule"] == rule].copy()
    if sub.empty:
        return sub
    spot_pr = df[df["rule"] == "SPOT"].groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(
        spot_pr, on=["dataset", "stream", "seed", "model"], how="left"
    )
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _paired_tests(
    s_avg: pd.DataFrame,
    focals: list[str],
    comparators_by_focal: dict[str, list[str]],
    metrics: tuple[str, ...] = CONTRAST_METRICS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for focal in focals:
        f_df = s_avg[s_avg["model"] == focal].set_index("stream")
        if f_df.empty:
            continue
        comps = [c for c in comparators_by_focal.get(focal, []) if c != focal]
        for col in metrics:
            if col not in f_df.columns:
                continue
            raw: list[dict[str, Any]] = []
            for comp in comps:
                c_df = s_avg[s_avg["model"] == comp].set_index("stream")
                common = f_df.index.intersection(c_df.index)
                if len(common) < 2 or col not in c_df.columns:
                    continue
                a = f_df.loc[common, col].to_numpy(dtype=np.float64)
                b = c_df.loc[common, col].to_numpy(dtype=np.float64)
                ds = f_df.loc[common, "dataset"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                a, b, ds = a[ok], b[ok], ds[ok]
                if len(a) < 2:
                    continue
                diff = a - b
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                lo, hi = _boot_ci(diff, n_boot=4000, seed=42)
                p_cl, cl_lo, cl_hi = _cluster_stats(diff, ds, n_boot=4000, seed=42)
                raw.append(
                    {
                        "focal": focal,
                        "comparator": comp,
                        "metric": col,
                        "n_streams": int(len(a)),
                        "focal_mean": float(np.mean(a)),
                        "comp_mean": float(np.mean(b)),
                        "diff_mean": float(np.mean(diff)),
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "cluster_ci_low": cl_lo,
                        "cluster_ci_high": cl_hi,
                        "p_wilcoxon": pval,
                        "p_cluster": p_cl,
                    }
                )
            for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
                r["p_bh"] = float(pb)
            rows.extend(raw)
    return rows


def summarize_dev19(out_csv: Path, summary_json: Path, seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Merge Dev-19 bake-off with verified references and emit exact tables, breakdowns, and Wilcoxon contrasts."""
    if not out_csv.exists():
        raise FileNotFoundError(f"Bake-off CSV not found: {out_csv}")
    df_new = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str})
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    dev19_streams = {f"{d}:{c}" for d, c in load_streams_19()}
    new_models = set(df_new["model"].unique().tolist())

    frames = [df_new]
    loaded_refs: list[dict[str, Any]] = []
    for rel_path, keep in REF_SPECS:
        p = ROOT / rel_path
        keep_eff = [m for m in keep if m not in new_models]
        if p.exists() and keep_eff:
            ref = pd.read_csv(p, dtype={"dataset": str, "channel": str})
            ref["stream"] = ref["dataset"].astype(str) + ":" + ref["channel"].astype(str)
            sub = ref[ref["model"].isin(keep_eff) & ref["stream"].isin(dev19_streams)].copy()
            if not sub.empty:
                frames.append(sub)
                loaded_refs.append({"source": rel_path, "models": sorted(sub["model"].unique().tolist())})

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all[df_all["stream"].isin(dev19_streams)].copy()

    payload: dict[str, Any] = {
        "meta": {
            "suite": "dev19",
            "n_streams": len(dev19_streams),
            "seeds": list(seeds),
            "n_boot": 4000,
            "device": torch.cuda.get_device_name(0) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu",
            "loaded_refs": loaded_refs,
            "models_n_streams_cal005": df_all[df_all["rule"] == "cal0.005"].groupby("model")["stream"].nunique().to_dict(),
        },
        "rules": {},
        "per_dataset": {},
        "macro_dataset": {},
        "contrasts_external": {},
        "contrasts_knockout": {},
    }

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)

    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df_all, rule)
        if s_avg.empty:
            continue
        cols = [c for c in SUMMARY_METRIC_COLS if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        sort_col = "pauc_er_05" if (rule in ("cal0.005", "SPOT") and tbl["pauc_er_05"].notna().any()) else "er_excess_perm"
        tbl = tbl.sort_values(sort_col, ascending=False)
        payload["rules"][rule] = tbl.to_dict("records")

        present = set(tbl["model"].tolist())
        per_ds, macro = _dataset_breakdown(s_avg, sorted(present))
        payload["per_dataset"][rule] = per_ds.to_dict("records")
        payload["macro_dataset"][rule] = macro.to_dict("records")

        focals_ext = [m for m in (*CANDIDATE_NAMES, *ZERO_PARAM_CONTROLS) if m in present]
        ext_map = {f: [c for c in (*EXTERNAL_COMPARATORS, *CANDIDATE_NAMES) if c in present and c != f] for f in focals_ext}
        payload["contrasts_external"][rule] = _paired_tests(s_avg, focals_ext, ext_map)

        focals_ko = [m for m in CANDIDATE_NAMES if m in present]
        ko_map = {
            m: [_canonical_arm_name(m, ab) for ab in CANDIDATE_ABLATIONS[m] if ab != "full" and _canonical_arm_name(m, ab) in present]
            for m in focals_ko
        }
        payload["contrasts_knockout"][rule] = _paired_tests(s_avg, focals_ko, ko_map)

        show = [
            c for c in (
                "model", "n_streams", "n_params", "seed_time_s",
                "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr",
            ) if c in tbl.columns
        ]
        print(f"\n=== DEV-19 FLUID V2 BAKE-OFF ({rule}) ===")
        print(tbl[show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

        if rule == "cal0.005":
            piv = per_ds.pivot(index="model", columns="dataset", values="pauc_er_05")
            piv["Macro6"] = piv.mean(axis=1)
            piv = piv.sort_values("Macro6", ascending=False)
            print("\n=== DEV-19 PER-DATASET pA@5 (cal0.005) ===")
            print(piv.to_string(float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

            key_comps = {"FluidFlow_RelTrans", "Unwhitened_MultiLagDiff_ZeroPred", "RidgeWhitened_MultiLagDiff_ZeroPred", "CausalTwoSided_ZeroPred", "Centered_AE", "Centered_MultiLagDiff_ZeroPred"}
            ext_df = pd.DataFrame(payload["contrasts_external"][rule])
            if not ext_df.empty:
                sub_e = ext_df[ext_df["comparator"].isin(key_comps) & ext_df["metric"].isin(["pauc_er_05", "pauc_er_01", "pr_auc", "test_fpr"])]
                print("\n=== DEV-19 PAIRED WILCOXON vs KEY REFERENCES (cal0.005) ===")
                print(sub_e[["focal", "comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh"]].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

            ko_df = pd.DataFrame(payload["contrasts_knockout"][rule])
            if not ko_df.empty:
                sub_k = ko_df[ko_df["metric"].isin(["pauc_er_05", "pauc_er_01", "pr_auc", "f1", "test_fpr"])]
                print("\n=== DEV-19 KNOCKOUT ABLATION CONTRASTS (cal0.005) ===")
                print(sub_k[["focal", "comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh"]].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    atomic_write_json(payload, summary_json)
    print(f"\nSaved summary JSON -> {summary_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--mode",
        required=True,
        choices=("controls", "smoke", "candidates", "ablations", "full", "summarize"),
    )
    ap.add_argument("--models", nargs="+", choices=CANDIDATE_NAMES, default=list(CANDIDATE_NAMES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fluid_v2_dev19.csv")
    ap.add_argument("--summary", type=Path, default=ROOT / "reports" / "fluid_v2_dev19.json")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--controls-only", action="store_true", help="For --mode smoke: skip V2 candidates.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    models = tuple(args.models)
    resume = not args.no_resume

    if args.mode == "smoke":
        run_smoke_test(models, device, include_candidates=not args.controls_only)
        return
    if args.mode == "summarize":
        summarize_dev19(args.out, args.summary, seeds, device)
        return

    run_controls = args.mode in ("controls", "candidates", "full")
    jobs: list[tuple[str, str]] = []
    if args.mode in ("candidates", "full"):
        jobs.extend((m, "full") for m in models)
    if args.mode in ("ablations", "full"):
        jobs.extend((m, ab) for m in models for ab in CANDIDATE_ABLATIONS[m] if ab != "full")

    run_dev19_bakeoff(run_controls=run_controls, candidate_jobs=jobs, seeds=seeds, out_csv=args.out, resume=resume, device=device)
    summarize_dev19(args.out, args.summary, seeds, device)


if __name__ == "__main__":
    main()
