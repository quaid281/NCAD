#!/usr/bin/env python3
"""Centered-TimesNet and Centered-CATCH GPU Factorial Benchmark, Probe B1, and K=9 Profiling.

Replicates the exact 5-block chronological splits (64-step isolation gaps, float64 train
standardization), 3 seeds {42, 123, 456}, cal0.005 + static SPOT calibration, and metrics
used in Tables II, III, and V of the Galilean-LJEPA TNNLS manuscript with strictly leak-free
float64 causal window centering and frozen published hyperparameters ([INV-FROZEN-DEV-ONLY]).
"""

from __future__ import annotations

import argparse, gc, json, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
from src.models._jepa_utils import whiten_residuals
from src.models.baselines import CATCH, TimesNet
from src.models.fluid_ad._common import TRAIL_LEN, rms_norm
from src.models.galilean_ljepa import build_galilean_ljepa

from scripts.analyze_fluid_vs_sota import _bh_adjust
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _paired_tests, _record_scores, _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import BASE, _holm, _load_with_refs
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_spectral_ns_centered_baselines import ConvMLPAE
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import saliency_rms_np
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

SEEDS: tuple[int, ...] = (42, 123, 456)
SUITE_N: dict[str, int] = {"archive118": 118, "holdout131": 131}
MODEL_KIND: dict[str, str] = {"Centered_CATCH": "catch", "Centered_TimesNet": "timesnet"}
METRIC_COLS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr",
)
SUMMARY_COLS: tuple[str, ...] = (*METRIC_COLS, "exact_pauc_05", "n_params", "seed_time_s")
ARCH_CSV = ROOT / "reports" / "centered_sota_arch118.csv"
HOLD_CSV = ROOT / "reports" / "centered_sota_holdout131.csv"
SUM_JSON = ROOT / "reports" / "centered_sota_summary.json"
HOLDOUT_TIMESNET_NOTE = (
    "Centered_TimesNet omitted on Holdout-131 (matching Table III, where uncentered TimesNet is also "
    "not evaluated): per-window causal TimesNet takes ~138 us/window (~4.8 h across 43M windows x 3 seeds)."
)


def causal_window_center_f64(x: torch.Tensor) -> torch.Tensor:
    """Center `(B, W, K)` causal windows in float64 using strictly samples inside each window."""
    if x.ndim != 3 or x.shape[1] == 0:
        raise ValueError(f"Expected 3D non-empty tensor (B, W, K), got shape {tuple(x.shape)}.")
    x64 = x.to(torch.float64)
    return (x64 - x64.mean(dim=1, keepdim=True)).to(x.dtype)


class CenteredWindowWrapper(nn.Module):
    """Leak-free float64 causal window-centering wrapper for TimesNet and CATCH (zero extra params)."""

    def __init__(self, backbone: nn.Module, kind: str, center: bool = True) -> None:
        super().__init__()
        if kind not in ("catch", "timesnet"):
            raise ValueError(f"Unsupported kind={kind!r}; expected 'catch' or 'timesnet'.")
        self.backbone, self.kind, self.center = backbone, kind, bool(center)

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        return causal_window_center_f64(x) if self.center else x

    def compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        xc = self._prep(x)
        return self.backbone.compute_loss(xc) if self.kind == "catch" else F.mse_loss(self.backbone(xc, per_sample_fft=False), xc)

    @torch.inference_mode()
    def score_batch(self, x: torch.Tensor, context_len: int = C) -> torch.Tensor:
        self.eval()
        xc = self._prep(x)
        if self.kind == "catch":
            return self.backbone.compute_anomaly_scores(xc, context_len=context_len)
        return self.backbone.compute_anomaly_scores(xc, per_sample_fft=True)[:, context_len:].mean(dim=-1)


def build_centered_sota(kind: str, k_ch: int, device: torch.device, *, center: bool = True, seq_len: int = W) -> CenteredWindowWrapper:
    """Construct frozen published-hyperparameter CATCH or TimesNet inside `CenteredWindowWrapper`."""
    if kind == "catch":
        backbone: nn.Module = CATCH(c_in=int(k_ch), seq_len=int(seq_len), patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05)
    elif kind == "timesnet":
        backbone = TimesNet(c_in=int(k_ch), d_model=48, d_ff=96, e_layers=2, per_sample_fft=True)
    else:
        raise ValueError(f"Unsupported kind={kind!r}.")
    return CenteredWindowWrapper(backbone, kind=kind, center=center).to(device)


def train_centered_sota(
    kind: str, tr_w: np.ndarray, val_mon_w: np.ndarray, k_ch: int, seed: int, device: torch.device,
    *, center: bool = True, epochs_override: int | None = None,
) -> CenteredWindowWrapper:
    """Train CATCH or TimesNet with frozen published hyperparameters and host-CPU early stopping."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = build_centered_sota(kind, k_ch, device, center=center, seq_len=int(tr_w.shape[1]))
    epochs = int(epochs_override) if epochs_override is not None else 10
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5) if kind == "timesnet" else None
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)
    bs, val_bs = (64 if len(tr_gpu) >= 256 else 16), (64 if kind == "catch" else 512)
    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(tr_gpu[perm[i : i + bs]])
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if sched is not None:
            sched.step()
        model.eval()
        tot, n_v = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_gpu), val_bs):
                vb = val_gpu[i : i + val_bs]
                tot += float(model.compute_loss(vb).detach().cpu().item()) * len(vb)
                n_v += len(vb)
        v_loss = tot / max(n_v, 1)
        if (v_loss < best_loss - 1e-5) if kind == "catch" else (ep == 1 or v_loss < best_loss - 1e-4):
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if epochs_override is None and ((kind == "catch" and no_imp >= 4) or (kind == "timesnet" and ep >= 4 and no_imp >= 3)):
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    del tr_gpu, val_gpu, opt, sched, best_state
    return model


def score_windows_sota(model: CenteredWindowWrapper, windows: np.ndarray, k_ch: int, device: torch.device) -> np.ndarray:
    """Strictly causal batched evaluation under `torch.inference_mode()` with adaptive safe batching."""
    bs = (4096 if k_ch <= 4 else (2048 if k_ch <= 16 else (512 if k_ch <= 40 else 256))) if model.kind == "catch" else 1024
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(windows), bs):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + bs])).float().to(device)
            chunks.append(model.score_batch(xb, context_len=C).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def run_suite(
    suite: str, models: tuple[str, ...], out_csv: Path, seeds: tuple[int, ...],
    device: torch.device, resume: bool = True, max_streams: int | None = None,
) -> pd.DataFrame:
    """Run frozen Centered-SOTA models across `suite` with atomic per-stream CSV checkpointing."""
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        todo = [(int(sd), m) for sd in seeds for m in models if (str(ds), str(ch), int(sd), m) not in done]
        if not todo:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        for sd, m in todo:
            ts = time.perf_counter()
            model = train_centered_sota(MODEL_KIND[m], sp["tr_w"], sp["val_mon_w"], k_ch, sd, device, center=True)
            n_p = int(sum(p.numel() for p in model.parameters()))
            va_s, te_s = score_windows_sota(model, sp["va_w"], k_ch, device), score_windows_sota(model, sp["te_w"], k_ch, device)
            _record_scores(m, va_s, te_s, sp, ds, ch, k_ch, t_nom, sd, n_p, float(time.perf_counter() - ts), y, cache, rows)
            done.add((str(ds), str(ch), sd, m))
            del model, va_s, te_s
        del sp, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(f"[CSOTA {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)", flush=True)
    return pd.DataFrame(rows)


def run_probe_b1(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Run exact Probe B1 (+15 sigma constant-offset parity) on centered and uncentered CATCH/TimesNet."""
    arms = (("Centered_CATCH", "catch", True), ("Centered_TimesNet", "timesnet", True), ("CATCH", "catch", False), ("TimesNet", "timesnet", False))
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        x_nom = generate_nominal_telemetry(3000, seed=sd * 100 + 66)
        sp_nom = _split_nominal_5block_post(train, x_nom)
        n_fit = (len(train) - int(len(train) * 0.35)) - max(416, int(len(train) * 0.22))
        sd_tr = train[:n_fit].astype(np.float64).std(0)
        pre_sc = np.where(sd_tr < 1e-8, 1.0, np.maximum(sd_tr, 0.01))
        sp_sh = _split_nominal_5block_post(train, x_nom + (15.0 * pre_sc).astype(np.float32))
        te64 = np.ascontiguousarray(sp_nom["te_w"][:256], dtype=np.float64)
        probe_pair = np.concatenate([te64, te64 + 15.0], axis=0)
        c64 = causal_window_center_f64(torch.from_numpy(probe_pair).to(device))
        f64_err = float((c64[:256] - c64[256:]).abs().max().item())

        for name, kind, is_cen in arms:
            model = train_centered_sota(kind, sp_nom["tr_w"], sp_nom["val_mon_w"], K_CHANNELS, sd, device, center=is_cen)
            va_s = score_windows_sota(model, sp_nom["va_w"], K_CHANNELS, device)
            v_s, _, _ = _series((va_s, va_s[:1]), sp_nom["len_va"], W, "trailing")
            tau = float(_rate_threshold(v_s[: len(v_s) // 2], 0.005))
            prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
            try:
                torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
                s_pr = score_windows_sota(model, probe_pair.astype(np.float32), K_CHANNELS, device)
            finally:
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev
            d_pr = np.abs(s_pr[:256] - s_pr[256:])
            abs_err, rel_err = float(d_pr.max()), float((d_pr / np.maximum(1.0, np.abs(s_pr[:256]))).max())
            _, base_t, _ = _series((va_s[:1], score_windows_sota(model, sp_nom["te_w"], K_CHANNELS, device)), W, len(x_nom), "trailing")
            _, sh_t, _ = _series((va_s[:1], score_windows_sota(model, sp_sh["te_w"], K_CHANNELS, device)), W, len(x_nom), "trailing")
            fpr_nom, fpr_sh = float(np.mean(base_t > tau)), float(np.mean(sh_t > tau))
            if is_cen and (f64_err > 1e-13 or rel_err > 1e-4 or abs(fpr_nom - fpr_sh) > 1e-3):
                raise AssertionError(f"Probe B1 failure for {name} seed={sd}: f64={f64_err:.2e}, rel={rel_err:.2e}, dfpr={abs(fpr_nom - fpr_sh):.4f}")
            rows.append({
                "seed": int(sd), "model": name, "tau_cal005": tau, "f64_center_err": f64_err if is_cen else float("nan"),
                "shift15_abs_err_noTF32": abs_err, "shift15_rel_err_noTF32": rel_err,
                "fpr_nominal": fpr_nom, "fpr_post_shift15": fpr_sh, "stream_max_abs_diff": float(np.max(np.abs(base_t - sh_t))),
            })
            del model
        gc.collect()
    df_b = pd.DataFrame(rows)
    num = [c for c in df_b.select_dtypes("number").columns if c != "seed"]
    return {"agg": df_b.groupby("model", as_index=False)[num].max().to_dict("records"), "per_seed": rows}


def _time_b1_step(fn, device: torch.device, warmup: int = 50, n_mean: int = 300, n_dist: int = 200) -> dict[str, float]:
    """Measure warmed-up batch-1 mean, median, and p95 latency (ms/step) with strict CUDA sync."""
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        sync()
        t0 = time.perf_counter()
        for _ in range(n_mean):
            fn()
        sync()
        mean_ms = 1000.0 * (time.perf_counter() - t0) / float(n_mean)
        dts = np.empty(n_dist, dtype=np.float64)
        for i in range(n_dist):
            sync()
            ts = time.perf_counter()
            fn()
            sync()
            dts[i] = 1000.0 * (time.perf_counter() - ts)
    return {"mean_ms": float(mean_ms), "median_ms": float(np.median(dts)), "p95_ms": float(np.percentile(dts, 95)), "throughput_steps_per_s": float(1000.0 / max(mean_ms, 1e-9))}


def run_latency_profile(device: torch.device) -> dict[str, Any]:
    """Profile exact batch-1 causal inference latency and peak GPU memory on GECCO (K=9)."""
    train, test, _ = load_stream("GECCO", "water_quality")
    sp = _split_nominal_5block_post(train, test)
    k_ch = int(train.shape[1])
    x320_np = np.ascontiguousarray(sp["te_w"][:1], dtype=np.float32)
    x64_np = np.ascontiguousarray(x320_np[:, -TRAIL_LEN:, :], dtype=np.float32)
    del train, test, sp

    def _build_runner(name: str, dev: torch.device):
        torch.manual_seed(42)
        x320, x64 = torch.from_numpy(x320_np).to(dev), torch.from_numpy(x64_np).to(dev)
        if name in ("Galilean-LJEPA", "Galilean-LJEPA-Rand"):
            m = build_galilean_ljepa(k_ch, dev, target_mode="prefix", untrained_identity=(name == "Galilean-LJEPA-Rand")).eval()
            m.precision_fitted.fill_(True)
            m.precision_matrix.copy_(torch.eye(96, device=dev))
            w_b, r_sc = np.ones((1, 3, 32), dtype=np.float32), np.ones((1, 3, 32), dtype=np.float32)
            n_p = int(sum(p.numel() for p in m.parameters()))

            def step():
                _, _, _, zp, zt = m.forward(x320[:, :C], x320[:, C:])
                raw = (zt - zp).detach()
                white = whiten_residuals(raw.reshape(1, 96) - m.residual_mean, m.precision_matrix).reshape(1, 3, 32)
                ew = w_b * white.cpu().numpy() + (1.0 - w_b) * (raw.cpu().numpy() / r_sc)
                return float(saliency_rms_np(ew.reshape(1, 96))[0])

            return m, step, n_p, (0 if name == "Galilean-LJEPA-Rand" else n_p)
        if name == "Centered-MultiLag":
            lags, sc = (1, 4, 16), torch.ones((3, 1, 1, k_ch), device=dev, dtype=torch.float32)

            def step():
                xc = causal_window_center_f64(x64)
                return float(torch.stack([rms_norm(((xc[:, d:, :] - xc[:, :-d, :]) / float(d)) / sc[li], dim=-1)[:, -4:].mean(dim=1) for li, d in enumerate(lags)]).mean().item())

            return sc, step, 0, 0
        if name == "Centered-AE":
            m = ConvMLPAE(k_ch=k_ch, s_len=TRAIL_LEN, center_dc=True).to(dev).eval()
            n_p = int(sum(p.numel() for p in m.parameters()))
            return m, (lambda: float(m.extract_observables(x64)["shock"].item())), n_p, n_p
        m = build_centered_sota("catch" if name == "Centered-CATCH" else "timesnet", k_ch, dev, center=True, seq_len=W).eval()
        n_p = int(sum(p.numel() for p in m.parameters()))
        return m, (lambda: float(m.score_batch(x320, context_len=C).item())), n_p, n_p

    names = ("Galilean-LJEPA", "Galilean-LJEPA-Rand", "Centered-MultiLag", "Centered-AE", "Centered-CATCH", "Centered-TimesNet")
    records, cpu_dev = [], torch.device("cpu")
    if device.type == "cuda":
        _ = torch.linalg.matrix_norm(torch.randn(16, 16, device=device) @ torch.randn(16, 16, device=device))
        torch.cuda.synchronize(device)
    for name in names:
        rec: dict[str, Any] = {"model": name, "stream": "GECCO:water_quality", "k_channels": k_ch}
        if device.type == "cuda":
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(device)
            base_b = int(torch.cuda.memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
            obj, fn, n_p, t_p = _build_runner(name, device)
            stats_g = _time_b1_step(fn, device, warmup=50, n_mean=300, n_dist=200)
            peak_b = int(torch.cuda.max_memory_allocated(device))
            rec.update({"n_params": n_p, "trained_params": t_p, "gpu_peak_allocated_mb": round(peak_b / 2**20, 3), "gpu_peak_delta_mb": round(max(0, peak_b - base_b) / 2**20, 3), **{f"gpu_{k}": round(v, 4) for k, v in stats_g.items()}})
            del obj, fn
        prev_th = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            obj_c, fn_c, n_p, t_p = _build_runner(name, cpu_dev)
            rec.setdefault("n_params", n_p); rec.setdefault("trained_params", t_p)
            rec.update({f"cpu_1t_{k}": round(v, 4) for k, v in _time_b1_step(fn_c, cpu_dev, warmup=15, n_mean=60, n_dist=40).items()})
            del obj_c, fn_c
        finally:
            torch.set_num_threads(prev_th)
        records.append(rec)
    return {"stream": "GECCO:water_quality", "k_channels": k_ch, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "models": records}


def _compute_contrasts(s_avg: pd.DataFrame, focal_pairs: dict[str, list[str]], all_comps: list[str]) -> list[dict[str, Any]]:
    """Compute paired Wilcoxon, Holm, BH, 4,000-boot CI, and cluster permutation p-values."""
    full_rows = _paired_tests(s_avg, [BASE], {BASE: [c for c in all_comps if c != BASE]}, metrics=METRIC_COLS)
    full_adj: dict[tuple[str, str, str], tuple[float, float]] = {}
    for met in METRIC_COLS:
        grp = [r for r in full_rows if r["metric"] == met]
        p_raw = [float(r["p_wilcoxon"]) for r in grp]
        for r, ph, pb in zip(grp, _holm(p_raw), _bh_adjust(p_raw)):
            full_adj[(r["focal"], r["comparator"], met)] = (float(ph), float(pb))

    out = _paired_tests(s_avg, list(focal_pairs.keys()), focal_pairs, metrics=METRIC_COLS)
    for key in {(r["focal"], r["metric"]) for r in out}:
        grp = [r for r in out if (r["focal"], r["metric"]) == key]
        p_raw = [float(r["p_wilcoxon"]) for r in grp]
        for r, ph, pb in zip(grp, _holm(p_raw), _bh_adjust(p_raw)):
            r["p_holm_sota_family"], r["p_bh_sota_family"] = float(ph), float(pb)
            r["p_holm_full_family"], r["p_bh_full_family"] = full_adj.get((r["focal"], r["comparator"], r["metric"]), (float("nan"), float("nan")))
    return out


def _summarize_suite(suite: str, new_csv: Path, gljepa_csv: Path, extra_models: tuple[str, ...]) -> dict[str, Any]:
    """Join Centered-SOTA CSV with frozen Galilean-LJEPA + reference CSVs and compute all stats."""
    df_ref, loaded = _load_with_refs(suite, gljepa_csv)
    df_new = pd.read_csv(new_csv, dtype={"dataset": str, "channel": str})
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    df = pd.concat([df_ref[~df_ref["model"].isin(set(df_new["model"]))], df_new], ignore_index=True)

    focus = [BASE, "Galilean_LJEPA_Untrained_Rand", *extra_models, "CATCH", "TimesNet"]
    res: dict[str, Any] = {"meta": {"n_streams_expected": SUITE_N[suite], "loaded_refs": loaded, "new_csv": str(new_csv)}, "rules": {}}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule)
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        mcols = [c for c in METRIC_COLS if c in s_avg.columns]
        all_tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        all_tbl["n_streams"] = all_tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        all_models = sorted(all_tbl["model"].tolist())
        focus_ok = [m for m in focus if m in set(all_models)]
        per_ds = s_avg[s_avg["model"].isin(focus_ok)].groupby(["dataset", "model"], as_index=False)[mcols].mean()
        macro = per_ds.groupby("model", as_index=False)[mcols].mean().sort_values("pauc_er_05", ascending=False)
        rule_blk: dict[str, Any] = {
            "overall": all_tbl[all_tbl["model"].isin(focus_ok)].sort_values("pauc_er_05", ascending=False).to_dict("records"),
            "macro": macro.to_dict("records"),
            "per_dataset": per_ds.to_dict("records"),
        }
        if suite == "archive118":
            ex = s_avg[(s_avg["dataset"] != "SMAP") & s_avg["model"].isin(focus_ok)].groupby("model", as_index=False)[cols].mean()
            ge = s_avg[(s_avg["dataset"] == "GECCO") & s_avg["model"].isin(focus_ok)][["model", "pauc_er_05", "pauc_er_01", "event_recall", "test_fpr", "hold_fpr"]]
            rule_blk["ex_smap"], rule_blk["gecco"] = ex.sort_values("pauc_er_05", ascending=False).to_dict("records"), ge.sort_values("test_fpr").to_dict("records")
            pairs = {BASE: ["Centered_TimesNet", "Centered_CATCH", "TimesNet", "CATCH"], "Centered_TimesNet": ["TimesNet"], "Centered_CATCH": ["CATCH"]}
        else:
            ecg = s_avg[s_avg["dataset"].isin(("MITDB", "SVDB")) & s_avg["model"].isin(focus_ok)].groupby("model", as_index=False)[cols].mean()
            cic = s_avg[(s_avg["dataset"] == "cicids") & s_avg["model"].isin(focus_ok)].groupby("model", as_index=False)[cols].mean()
            rule_blk["ecg_125"], rule_blk["cicids_6"] = ecg.sort_values("pauc_er_05", ascending=False).to_dict("records"), cic.sort_values("pauc_er_05", ascending=False).to_dict("records")
            pairs = {BASE: ["Centered_CATCH", "CATCH"], "Centered_CATCH": ["CATCH"]}
        rule_blk["contrasts"] = _compute_contrasts(s_avg, pairs, all_models)
        res["rules"][rule] = rule_blk
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", required=True, choices=("probe_b1", "latency", "archive118", "holdout131", "summarize", "all"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.30, device.index or 0)
    seeds, resume = tuple(int(s) for s in args.seeds), not args.no_resume
    phases = ("probe_b1", "latency", "archive118", "holdout131", "summarize") if args.phase == "all" else (args.phase,)
    summary: dict[str, Any] = json.loads(SUM_JSON.read_text(encoding="utf-8")) if SUM_JSON.exists() else {}

    for ph in phases:
        if ph == "probe_b1":
            summary["probe_b1"] = run_probe_b1(seeds, device); atomic_write_json(summary, SUM_JSON); print(f"[PROBE-B1] Done -> {SUM_JSON}", flush=True)
        elif ph == "latency":
            summary["latency_memory_k9"] = run_latency_profile(device); atomic_write_json(summary, SUM_JSON); print(f"[LATENCY] Done -> {SUM_JSON}", flush=True)
        elif ph == "archive118":
            run_suite("archive118", ("Centered_CATCH", "Centered_TimesNet"), ARCH_CSV, seeds, device, resume, args.max_streams)
        elif ph == "holdout131":
            run_suite("holdout131", ("Centered_CATCH",), HOLD_CSV, seeds, device, resume, args.max_streams)
        elif ph == "summarize":
            summary["meta"] = {
                "seeds": list(seeds), "n_boot": 4000, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "torch_version": torch.__version__, "cuda_version": str(torch.version.cuda),
                "centering": "float64 causal per-window mean subtraction (x - mean_t(x)) inside CenteredWindowWrapper; TimesNet eval uses per_sample_fft=True",
                "holdout131_timesnet_note": HOLDOUT_TIMESNET_NOTE,
            }
            if ARCH_CSV.exists():
                summary["archive118"] = _summarize_suite("archive118", ARCH_CSV, ROOT / "reports" / "galilean_ljepa_arch118.csv", ("Centered_CATCH", "Centered_TimesNet"))
            if HOLD_CSV.exists():
                summary["holdout131"] = _summarize_suite("holdout131", HOLD_CSV, ROOT / "reports" / "galilean_ljepa_holdout131.csv", ("Centered_CATCH",))
            atomic_write_json(summary, SUM_JSON); print(f"[SUMMARY] Saved -> {SUM_JSON}", flush=True)


if __name__ == "__main__":
    main()
