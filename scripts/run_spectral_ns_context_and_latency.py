#!/usr/bin/env python3
"""Part A.2 (Dev-19 Context-Length Sensitivity) & Part C (Latency/VRAM/Cayley-Cache Benchmark).

Produces:
  - `reports/spectralns_context_dev19.{csv,json}`: Dev-19 (n=19, 3 seeds {42, 123, 456})
    proportional mask sweep `(S, E) in {(32,4), (64,8), (128,16), (256,32)}` and
    fixed mask sweep `(S, E) in {(128,8), (256,8)}` under the exact 5-block protocol.
  - `reports/spectralns_latency_bench.json`: RTX 5090 + CPU batch-1 latency (ms),
    batch-512 throughput (windows/s), peak VRAM (MB), and uncached vs precomputed-cached
    Cayley `U` inference benchmark for SpectralNS, MeanSub_Linear, BrenierFlow,
    HelmholtzFluid, FluidFlow-RelTrans, CATCH, and TimesNet at `K=25, S=64` (plus
    deployed `W=320` for 320-step baselines).
"""

from __future__ import annotations

import argparse
import gc
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import src.models BEFORE scripts.tnnls_revision / src.scoring.
from src.models._jepa_utils import whiten_residuals
from src.models.baselines.catch import CATCH
from src.models.baselines.timesnet import TimesNet
from src.models.fluid_ad import (
    BrenierFlowAD,
    HelmholtzFluidNet,
    SpectralNSBlock,
    SpectralNSOperatorAD,
    TailMatchedUnion,
    score_split_blocks,
)
from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS,
    _stride_cap,
    compute_safe_scaler,
    rms_norm,
    slice_post_blocks,
    slice_trailing,
    train_fluid_model,
)
from src.models.fluid_laminar_jepa import FluidFlowLaminarJEPAModel, build_fluid_laminar_model

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_spectral_ns_reviewer_ablations import MeanSubLinearAD
from scripts.tnnls_revision.common_eval import (
    _series,
    atomic_write_csv,
    atomic_write_json,
    load_streams_19,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT = (42, 123, 456)
SHOCK_ONLY_CFG: dict[str, Any] = {"fusion": "max", "use_clamp": True, "mode": "shock_only"}
CONTEXT_CONFIGS: tuple[tuple[str, int, int, str], ...] = (
    ("SpectralNS_S32_E4", 32, 4, "proportional"),
    ("SpectralNS_S64_E8", 64, 8, "proportional"),
    ("SpectralNS_S128_E16", 128, 16, "proportional"),
    ("SpectralNS_S256_E32", 256, 32, "proportional"),
    ("SpectralNS_S128_E8", 128, 8, "fixed_mask"),
    ("SpectralNS_S256_E8", 256, 8, "fixed_mask"),
)


def _tail_shock(e_tail: torch.Tensor) -> torch.Tensor:
    fft = torch.fft.rfft(e_tail, dim=1) / float(max(e_tail.shape[1], 1))
    omega = torch.linspace(0.0, 1.0, fft.shape[1], device=e_tail.device, dtype=e_tail.dtype).view(1, -1, 1)
    h1_tail = torch.sqrt(torch.mean((omega ** 2) * (fft.real ** 2 + fft.imag ** 2), dim=(1, 2)) + 1e-8)
    return 0.5 * rms_norm(e_tail, dim=-1).mean(dim=1) + 0.5 * h1_tail


class ConfigurableEddySpectralNS(SpectralNSOperatorAD):
    """Exact SpectralNSOperatorAD with explicit `(s_len, eddy_len)` for context-length sweeps."""

    def __init__(self, k_ch: int, s_len: int, eddy_len: int, d_model: int = 32) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, d_model=d_model)
        if not (1 <= int(eddy_len) < int(s_len)):
            raise ValueError(f"Expected 1 <= eddy_len < s_len, got eddy_len={eddy_len}, s_len={s_len}.")
        self.eddy_len = int(eddy_len)

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        x_norm, x_dc, x_osc = self._split_galilean(x_cur)
        bsz, s_len, _ = x_osc.shape
        dev = x_osc.device
        eddy = min(self.eddy_len, max(1, s_len - 1))
        starts = torch.randint(0, max(1, s_len - eddy + 1), (bsz, 1), device=dev, generator=rng)
        t_idx = torch.arange(s_len, device=dev).view(1, s_len)
        obs_mask = ((t_idx < starts) | (t_idx >= starts + eddy)).float().unsqueeze(-1)
        eps = torch.randn(x_osc.shape, device=dev, dtype=x_osc.dtype, generator=rng)
        x_hat_osc = self._forward_osc(obs_mask * (x_osc + 0.25 * eps) + (1.0 - obs_mask) * self.mask_token, obs_mask)
        eps_dc = torch.randn(x_dc.shape, device=dev, dtype=x_dc.dtype, generator=rng)
        x_hat_dc = self.dc_net(x_dc + 0.15 * eps_dc)
        return F.mse_loss(x_hat_dc + x_hat_osc, x_norm) + 0.5 * self._h1_enstrophy_loss(x_hat_osc - x_osc)

    def _eval_eddy_residuals(
        self, x_cur: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, x_dc, x_osc = self._split_galilean(x_cur)
        bsz, s_len, _ = x_osc.shape
        dev = x_osc.device
        eddy = min(self.eddy_len, max(1, s_len - 1))
        m_tail = torch.ones((bsz, s_len, 1), device=dev, dtype=x_osc.dtype)
        m_tail[:, -eddy:, :] = 0.0
        m_full = torch.ones((bsz, s_len, 1), device=dev, dtype=x_osc.dtype)
        noise = 0.25 * self.eval_eps[:, :s_len, :].expand(bsz, -1, -1)
        x_in = torch.cat([m_tail * x_osc + (1.0 - m_tail) * self.mask_token, x_osc + noise, x_osc - noise], dim=0)
        p_tail, p_pos, p_neg = self._forward_osc(x_in, torch.cat([m_tail, m_full, m_full], dim=0)).chunk(3, dim=0)
        return p_tail[:, -eddy:, :] - x_osc[:, -eddy:, :], 0.5 * (p_pos + p_neg) - x_osc, self.dc_net(x_dc) - x_dc, x_dc

    def eval_masked_tail_full(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, x_osc = self._split_galilean(x_cur)
        bsz, s_len, _ = x_osc.shape
        eddy = min(self.eddy_len, max(1, s_len - 1))
        m_tail = torch.ones((bsz, s_len, 1), device=x_osc.device, dtype=x_osc.dtype)
        m_tail[:, -eddy:, :] = 0.0
        return self._forward_osc(m_tail * x_osc + (1.0 - m_tail) * self.mask_token, m_tail), x_osc


def _cached_forward_osc(
    model: SpectralNSOperatorAD, x_in: torch.Tensor, obs_mask: torch.Tensor, cached_u: list[torch.Tensor]
) -> torch.Tensor:
    h = F.silu(model.in_proj(torch.cat([x_in, obs_mask], dim=-1)))
    s_len = h.shape[1]
    f_bins = s_len // 2 + 1
    omega = torch.linspace(0.0, 1.0, f_bins, device=h.device, dtype=h.dtype).view(1, f_bins, 1)
    for blk, u_orth in zip(model.blocks, cached_u):
        assert isinstance(blk, SpectralNSBlock)
        u_hat = torch.fft.rfft(h, dim=1)
        re_rot, im_rot = u_hat.real @ u_orth.T, u_hat.imag @ u_orth.T
        ang = blk.phase_slope * omega
        c_ph, s_ph = torch.cos(ang), torch.sin(ang)
        visc = torch.exp(-blk.viscosity * (omega ** 2))
        h_spec = torch.fft.irfft(
            torch.complex((re_rot * c_ph - im_rot * s_ph) * visc, (re_rot * s_ph + im_rot * c_ph) * visc),
            n=s_len, dim=1,
        )
        h = h + h_spec + blk.mlp(blk.norm(h))
    out = model.out_head(model.out_norm(h))
    return out - out.mean(dim=1, keepdim=True)


def _extract_shock_cached(
    model: ConfigurableEddySpectralNS, windows: np.ndarray, device: torch.device, batch_size: int = 1024
) -> dict[str, np.ndarray]:
    if len(windows) == 0:
        empty = np.empty(0, dtype=np.float32)
        return {"shock": empty, "state": empty}
    model.eval()
    sh_buf: list[np.ndarray] = []
    with torch.inference_mode():
        cached_u = [blk.cayley_orthogonal().detach() for blk in model.blocks]  # type: ignore[union-attr]
        s_len = int(windows.shape[1])
        eddy = min(model.eddy_len, max(1, s_len - 1))
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size], dtype=np.float32)).to(device)
            _, _, x_osc = model._split_galilean(xb)
            m_tail = torch.ones((xb.shape[0], s_len, 1), device=device, dtype=x_osc.dtype)
            m_tail[:, -eddy:, :] = 0.0
            p_tail = _cached_forward_osc(model, m_tail * x_osc + (1.0 - m_tail) * model.mask_token, m_tail, cached_u)
            sh_buf.append(_tail_shock(p_tail[:, -eddy:, :] - x_osc[:, -eddy:, :]).cpu().numpy().astype(np.float32))
    sh_arr = np.concatenate(sh_buf, axis=0)
    return {"shock": sh_arr, "state": np.zeros_like(sh_arr)}


def _hold_recon_metrics(model: ConfigurableEddySpectralNS, hold_w: np.ndarray, device: torch.device) -> dict[str, float]:
    if len(hold_w) == 0:
        return {"hold_masked_mse": float("nan"), "hold_visible_mse": float("nan"), "hold_zero_masked_mse": float("nan"), "hold_masked_r2": float("nan")}
    model.eval()
    m_sq = v_sq = z_sq = 0.0
    m_cnt = v_cnt = 0
    eddy = min(model.eddy_len, max(1, hold_w.shape[1] - 1))
    with torch.inference_mode():
        for i in range(0, len(hold_w), 512):
            xb = torch.from_numpy(np.ascontiguousarray(hold_w[i : i + 512], dtype=np.float32)).to(device)
            p_tail, tgt = model.eval_masked_tail_full(xb)
            e64, t64 = (p_tail - tgt).to(torch.float64), tgt.to(torch.float64)
            m_sq += float(torch.sum(e64[:, -eddy:, :] ** 2).item())
            v_sq += float(torch.sum(e64[:, :-eddy, :] ** 2).item())
            z_sq += float(torch.sum(t64[:, -eddy:, :] ** 2).item())
            m_cnt += int(e64[:, -eddy:, :].numel())
            v_cnt += int(e64[:, :-eddy, :].numel())
    m_mse, v_mse, z_mse = m_sq / max(m_cnt, 1), v_sq / max(v_cnt, 1), z_sq / max(m_cnt, 1)
    return {
        "hold_masked_mse": float(m_mse), "hold_visible_mse": float(v_mse),
        "hold_zero_masked_mse": float(z_mse), "hold_masked_r2": float(1.0 - m_mse / max(z_mse, 1e-12)),
    }


def run_context_sweep(streams: list[tuple[str, str]], seeds: tuple[int, ...], out_csv: Path, resume: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and out_csv.exists())
        else []
    )
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), name) in done for sd in seeds for name, _, _, _ in CONTEXT_CONFIGS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        val_src = sp["val_mon_w"] if len(sp["val_mon_w"]) > 0 else sp["tr_w"][-max(1, len(sp["tr_w"]) // 10) :]
        cache: dict[str, Any] = {}

        for name, s_len, eddy_len, sweep_type in CONTEXT_CONFIGS:
            assert s_len <= W, f"s_len={s_len} exceeds W={W}"
            if all((str(ds), str(ch), int(sd), name) in done for sd in seeds):
                continue
            tr_sub = slice_trailing(_stride_cap(sp["tr_w"], MAX_TRAIN_WINDOWS), s_len)
            val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), s_len)
            assert tr_sub.shape[1] == s_len and val_sub.shape[1] == s_len
            mean_tr, std_tr = compute_safe_scaler(tr_sub)
            splits, n_cal_w = slice_post_blocks(sp["post_w"], sp["te_w"], sp, s_len)
            hold_w = splits["va"][n_cal_w + S :] if len(splits["va"]) > n_cal_w + S else splits["va"][n_cal_w:]

            for sd in seeds:
                if (str(ds), str(ch), int(sd), name) in done:
                    continue
                ts = time.perf_counter()
                torch.manual_seed(int(sd))
                model = ConfigurableEddySpectralNS(k_ch, s_len=s_len, eddy_len=eddy_len).to(device)
                model.set_scaler(mean_tr, std_tr)
                n_params = int(sum(p.numel() for p in model.parameters()))
                train_fluid_model(model, tr_sub, val_sub, seed=int(sd), device=device)
                obs = {k: _extract_shock_cached(model, v, device) for k, v in splits.items()}
                dt = float(time.perf_counter() - ts)
                recon = _hold_recon_metrics(model, hold_w, device)

                sc = TailMatchedUnion(**SHOCK_ONLY_CFG).fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
                va_s, te_s = score_split_blocks(sc, obs["va"], obs["te"], n_cal_w)
                if not (np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))):
                    raise RuntimeError(f"Non-finite scores for {name} on {ds}:{ch} seed={sd}.")
                v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
                h_s = len(v_s) // 2
                if "y_tl" not in cache:
                    y_tl = y[tm]
                    segs = _fast_segs(y_tl)
                    cache["y_tl"], cache["segs"] = y_tl, segs
                    cache["has_both"] = bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
                y_tl, segs = cache["y_tl"], cache["segs"]
                ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01)) if cache["has_both"] else {"exact_pauc_05": float("nan"), "exact_pauc_01": float("nan")}
                meta = {
                    "dataset": str(ds), "channel": str(ch), "k_channels": int(k_ch), "t_nom": int(t_nom),
                    "seed": int(sd), "n_cal": float(len(sp["va_w"]) // 2), "n_params": int(n_params),
                    "s_len": int(s_len), "eddy_len": int(eddy_len), "sweep_type": sweep_type,
                    "seed_time_s": float(dt), "exact_pauc_05": float(ep["exact_pauc_05"]),
                    "exact_pauc_01": float(ep["exact_pauc_01"]), **recon,
                }
                eval_curve_and_rules(meta, name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)
                done.add((str(ds), str(ch), int(sd), name))
                del model, obs
                gc.collect()

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[CTX-D19 {idx:2d}/{len(streams)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def summarize_context(df: pd.DataFrame, out_json: Path, seeds: tuple[int, ...]) -> None:
    models = [c[0] for c in CONTEXT_CONFIGS]
    order = {m: i for i, m in enumerate(models)}
    payload: dict[str, Any] = {
        "meta": {"n_streams": int((df["dataset"].astype(str) + ":" + df["channel"].astype(str)).nunique()), "seeds": list(seeds)},
        "rules": {}, "contrasts_vs_S64_E8": {}, "exact_S64_E8_check": {},
    }
    ref_p = ROOT / "reports" / "fluid_ad_v4_dev19_ablation.csv"
    if ref_p.exists():
        ref = pd.read_csv(ref_p, dtype={"dataset": str, "channel": str})
        mrg = df[df["model"] == "SpectralNS_S64_E8"].merge(
            ref[ref["model"] == "SpectralNS_ShockOnly"], on=["dataset", "channel", "seed", "rule"], suffixes=("_cur", "_ref")
        )
        payload["exact_S64_E8_check"] = {
            "matched_rows": int(len(mrg)),
            "max_abs_diff": {
                k: float(np.max(np.abs(mrg[f"{k}_cur"].to_numpy(float) - mrg[f"{k}_ref"].to_numpy(float))))
                for k in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "test_fpr")
                if len(mrg) > 0
            },
        }

    cols = ["s_len", "eddy_len", "n_params", "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "hold_masked_mse", "hold_masked_r2", "seed_time_s"]
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)
    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        sub = df[df["rule"] == rule].copy()
        sub["stream"] = sub["dataset"].astype(str) + ":" + sub["channel"].astype(str)
        spot = df[df["rule"] == "SPOT"].copy()
        spot["stream"] = spot["dataset"].astype(str) + ":" + spot["channel"].astype(str)
        spot_pr = spot.groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
        sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
        s_avg = sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)
        tbl = s_avg.groupby("model", as_index=False)[[c for c in cols if c in s_avg.columns]].mean().sort_values("model", key=lambda s: s.map(order))
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        payload["rules"][rule] = tbl.to_dict("records")

        b_df = s_avg[s_avg["model"] == "SpectralNS_S64_E8"].set_index("stream")
        ct: list[dict[str, Any]] = []
        for col in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr"):
            raw: list[dict[str, Any]] = []
            for m in models:
                if m == "SpectralNS_S64_E8":
                    continue
                c_df = s_avg[s_avg["model"] == m].set_index("stream")
                common = b_df.index.intersection(c_df.index)
                diff = (c_df.loc[common, col] - b_df.loc[common, col]).to_numpy(dtype=np.float64)
                diff = diff[np.isfinite(diff)]
                if len(diff) < 2:
                    continue
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                lo, hi = _boot_ci(diff, n_boot=4000, seed=42)
                raw.append({"model": m, "metric": col, "comp_mean": float(c_df.loc[common, col].mean()), "base_mean": float(b_df.loc[common, col].mean()), "diff_mean": float(diff.mean()), "ci95_low": lo, "ci95_high": hi, "p_wilcoxon": pval})
            for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
                r["p_bh"] = float(pb)
            ct.extend(raw)
        payload["contrasts_vs_S64_E8"][rule] = ct
        if rule in ("cal0.005", "SPOT", "posthoc_f01"):
            show = [c for c in ("model", "s_len", "eddy_len", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "f1", "test_fpr", "hold_masked_r2") if c in tbl.columns]
            print(f"\n=== DEV-19 CONTEXT SWEEP ({rule}) ===")
            print(tbl[show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    atomic_write_json(payload, out_json)
    print(f"\nSaved -> {out_json}", flush=True)


def _time_fn(fn: Callable[[], torch.Tensor], device: torch.device, warmup: int, iters: int) -> dict[str, float]:
    is_cuda = device.type == "cuda"
    with torch.inference_mode():
        for _ in range(warmup):
            _ = fn()
        if is_cuda:
            torch.cuda.synchronize(device)
            base_alloc = float(torch.cuda.memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                starts[i].record()
                out = fn()
                ends[i].record()
                del out
            torch.cuda.synchronize(device)
            times_ms = [float(starts[i].elapsed_time(ends[i])) for i in range(iters)]
            peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            delta_mb = float(max(0.0, torch.cuda.max_memory_allocated(device) - base_alloc) / (1024 ** 2))
        else:
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                out = fn()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                del out
            peak_mb, delta_mb = 0.0, 0.0
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)), "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)), "iqr_ms": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "peak_vram_mb": peak_mb, "delta_vram_mb": delta_mb,
    }


def _bench_device(device: torch.device, k_ch: int = 25) -> dict[str, Any]:
    is_cuda = device.type == "cuda"
    w1, it1 = (30, 200) if is_cuda else (10, 60)
    w512, it512 = (15, 80) if is_cuda else (3, 10)
    torch.manual_seed(42)
    x1_64 = torch.randn(1, 64, k_ch, device=device)
    x512_64 = torch.randn(512, 64, k_ch, device=device)
    x1_320 = torch.randn(1, W, k_ch, device=device)
    x512_320 = torch.randn(512, W, k_ch, device=device)

    sns = SpectralNSOperatorAD(k_ch, s_len=64, d_model=32).to(device).eval()
    lin = MeanSubLinearAD(k_ch, s_len=64, d_model=32).to(device).eval()
    bren = BrenierFlowAD(k_ch, s_len=64, d_model=48).to(device).eval()
    helm = HelmholtzFluidNet(k_ch).to(device).eval()
    catch64 = CATCH(c_in=k_ch, seq_len=64, patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device).eval()
    catch320 = CATCH(c_in=k_ch, seq_len=W, patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device).eval()
    tnet64 = TimesNet(c_in=k_ch, d_model=48, d_ff=96, e_layers=2).to(device).eval()
    tnet320 = TimesNet(c_in=k_ch, d_model=48, d_ff=96, e_layers=2).to(device).eval()
    ff_jepa = build_fluid_laminar_model(k_ch, "FluidFlow_JEPA", device=device).eval()
    assert isinstance(ff_jepa, FluidFlowLaminarJEPAModel)

    with torch.inference_mode():
        cached_u = [blk.cayley_orthogonal().detach() for blk in sns.blocks]  # type: ignore[union-attr]

    def _sns_shock_uncached(x: torch.Tensor) -> torch.Tensor:
        _, _, x_osc = sns._split_galilean(x)
        m_tail = torch.ones((x.shape[0], x.shape[1], 1), device=device, dtype=x.dtype)
        m_tail[:, -8:, :] = 0.0
        p_tail = sns._forward_osc(m_tail * x_osc + (1.0 - m_tail) * sns.mask_token, m_tail)
        return _tail_shock(p_tail[:, -8:, :] - x_osc[:, -8:, :])

    def _sns_shock_cached(x: torch.Tensor) -> torch.Tensor:
        _, _, x_osc = sns._split_galilean(x)
        m_tail = torch.ones((x.shape[0], x.shape[1], 1), device=device, dtype=x.dtype)
        m_tail[:, -8:, :] = 0.0
        p_tail = _cached_forward_osc(sns, m_tail * x_osc + (1.0 - m_tail) * sns.mask_token, m_tail, cached_u)
        return _tail_shock(p_tail[:, -8:, :] - x_osc[:, -8:, :])

    def _sns_full_cached(x: torch.Tensor) -> torch.Tensor:
        _, x_dc, x_osc = sns._split_galilean(x)
        bsz, s_len, _ = x_osc.shape
        m_tail = torch.ones((bsz, s_len, 1), device=device, dtype=x.dtype)
        m_tail[:, -8:, :] = 0.0
        m_full = torch.ones((bsz, s_len, 1), device=device, dtype=x.dtype)
        noise = 0.25 * sns.eval_eps[:, :s_len, :].expand(bsz, -1, -1)
        x_in = torch.cat([m_tail * x_osc + (1.0 - m_tail) * sns.mask_token, x_osc + noise, x_osc - noise], dim=0)
        p_tail, p_pos, p_neg = _cached_forward_osc(sns, x_in, torch.cat([m_tail, m_full, m_full], dim=0), cached_u).chunk(3, dim=0)
        sh = _tail_shock(p_tail[:, -8:, :] - x_osc[:, -8:, :])
        st = 0.5 * rms_norm(0.5 * (p_pos + p_neg) - x_osc, dim=-1).mean(dim=1) + 0.5 * torch.sqrt(
            torch.mean((sns.dc_net(x_dc) - x_dc) ** 2, dim=(1, 2)) + 0.25 * torch.mean(x_dc ** 2, dim=(1, 2)) + 1e-8
        )
        return sh + st

    def _lin_shock(x: torch.Tensor) -> torch.Tensor:
        tgt, _ = lin._prep_target(x)
        m_tail = torch.ones((x.shape[0], x.shape[1], 1), device=device, dtype=x.dtype)
        m_tail[:, -8:, :] = 0.0
        p_tail = lin._forward_core(m_tail * tgt + (1.0 - m_tail) * lin.mask_token, m_tail)
        return _tail_shock(p_tail[:, -8:, :] - tgt[:, -8:, :])

    def _ff_infer(x: torch.Tensor, ctx_len: int) -> torch.Tensor:
        ctx_w, tgt_w = x[:, :ctx_len], x[:, ctx_len:]
        z_ctx = ff_jepa.context_encoder(ctx_w)
        z_pred, _, _ = ff_jepa.predictor.forward_with_diagnostics(z_ctx)
        raw = ff_jepa.encode_target_prefixes(tgt_w) - z_pred
        flat = raw.reshape(len(x), -1) - ff_jepa.residual_mean
        return whiten_residuals(flat, ff_jepa.precision_matrix)

    # Exact numerical equivalence check: uncached vs cached Cayley U
    with torch.inference_mode():
        diff_sh = float(torch.max(torch.abs(_sns_shock_uncached(x512_64) - _sns_shock_cached(x512_64))).item())
        ref_obs = sns.extract_observables(x512_64)
        diff_full = float(torch.max(torch.abs((ref_obs["shock"] + ref_obs["state"]) - _sns_full_cached(x512_64))).item())
    assert diff_sh < 1e-5 and diff_full < 1e-5, f"Cayley cache mismatch: sh={diff_sh}, full={diff_full}"

    specs: list[tuple[str, nn.Module, int, Callable[[torch.Tensor], torch.Tensor]]] = [
        ("SpectralNS_ShockOnly_Uncached", sns, 64, _sns_shock_uncached),
        ("SpectralNS_ShockOnly_CachedU", sns, 64, _sns_shock_cached),
        ("SpectralNS_FullPass_Uncached", sns, 64, lambda x: sns.extract_observables(x)["shock"]),
        ("SpectralNS_FullPass_CachedU", sns, 64, _sns_full_cached),
        ("MeanSub_Linear_ShockOnly", lin, 64, _lin_shock),
        ("BrenierFlow", bren, 64, lambda x: bren.extract_observables(x)["shock"]),
        ("HelmholtzFluid", helm, 64, lambda x: helm.extract_observables(x)["shock"]),
        ("CATCH_S64", catch64, 64, lambda x: catch64.compute_anomaly_scores(x, context_len=48)),
        ("TimesNet_S64", tnet64, 64, lambda x: tnet64.compute_anomaly_scores(x)),
        ("FluidFlow_RelTrans_S64", ff_jepa, 64, lambda x: _ff_infer(x, 48)),
        ("FluidFlow_RelTrans_W320", ff_jepa, W, lambda x: _ff_infer(x, C)),
        ("CATCH_W320", catch320, W, lambda x: catch320.compute_anomaly_scores(x, context_len=C)),
        ("TimesNet_W320", tnet320, W, lambda x: tnet320.compute_anomaly_scores(x)),
    ]

    results: list[dict[str, Any]] = []
    for name, mod, win_len, fn in specs:
        x1 = x1_64 if win_len == 64 else x1_320
        x512 = x512_64 if win_len == 64 else x512_320
        # For slow CPU W=320 batch-512 models, use 4 timed iters so total CPU bench stays crisp
        cur_w512, cur_it512 = (1, 4) if (not is_cuda and win_len == W) else (w512, it512)
        b1 = _time_fn(lambda: fn(x1), device, w1, it1)
        b512 = _time_fn(lambda: fn(x512), device, cur_w512, cur_it512)
        tput = 512.0 / (b512["median_ms"] / 1000.0)
        results.append({
            "model": name, "window_len": int(win_len), "k_ch": int(k_ch),
            "n_params": int(sum(p.numel() for p in mod.parameters())),
            "batch1_mean_ms": b1["mean_ms"], "batch1_median_ms": b1["median_ms"],
            "batch1_p95_ms": b1["p95_ms"], "batch1_iqr_ms": b1["iqr_ms"],
            "batch1_peak_vram_mb": b1["peak_vram_mb"], "batch1_delta_vram_mb": b1["delta_vram_mb"],
            "batch512_mean_ms": b512["mean_ms"], "batch512_median_ms": b512["median_ms"],
            "batch512_throughput_win_s": float(tput),
            "batch512_peak_vram_mb": b512["peak_vram_mb"], "batch512_delta_vram_mb": b512["delta_vram_mb"],
        })
        print(f"  [{device.type.upper()}] {name:30s} W={win_len:3d} params={results[-1]['n_params']:7d} b1={b1['median_ms']:.3f}ms b512={b512['median_ms']:.2f}ms tput={tput:9.0f}w/s vram512={b512['peak_vram_mb']:.1f}MB", flush=True)

    return {
        "cayley_cache_max_abs_diff_shock": diff_sh,
        "cayley_cache_max_abs_diff_full": diff_full,
        "models": results,
    }


def run_latency_bench(out_json: Path, k_ch: int = 25) -> None:
    orig_threads = int(torch.get_num_threads())
    payload: dict[str, Any] = {
        "meta": {
            "k_ch": int(k_ch),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "cpu_info": platform.processor() or platform.machine(),
            "cpu_default_threads": orig_threads,
            "torch_version": torch.__version__,
        },
        "cuda": {},
        "cpu_1thread": {},
        "cpu_4thread": {},
    }
    try:
        if torch.cuda.is_available():
            print("\n=== PART C LATENCY BENCHMARK (CUDA / RTX 5090, K=25) ===", flush=True)
            payload["cuda"] = _bench_device(torch.device("cuda"), k_ch=k_ch)
        for nt, key in ((1, "cpu_1thread"), (4, "cpu_4thread")):
            torch.set_num_threads(nt)
            print(f"\n=== PART C LATENCY BENCHMARK (CPU {nt}-thread, K=25) ===", flush=True)
            payload[key] = _bench_device(torch.device("cpu"), k_ch=k_ch)
    finally:
        torch.set_num_threads(orig_threads)
    atomic_write_json(payload, out_json)
    print(f"\nSaved -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("smoke", "context", "latency", "all"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds)

    ctx_csv = ROOT / "reports" / "spectralns_context_dev19.csv"
    ctx_json = ROOT / "reports" / "spectralns_context_dev19.json"
    lat_json = ROOT / "reports" / "spectralns_latency_bench.json"

    if args.stage == "smoke":
        tmp_csv = ROOT / "reports" / "_smoke_context.csv"
        df = run_context_sweep(load_streams_19()[:1], (seeds[0],), tmp_csv, resume=False)
        print(f"[OK] Context 1-stream smoke rows={len(df)}")
        tmp_csv.unlink(missing_ok=True)
        run_latency_bench(ROOT / "reports" / "_smoke_latency.json", k_ch=25)
        (ROOT / "reports" / "_smoke_latency.json").unlink(missing_ok=True)
        return
    if args.stage in ("context", "all"):
        df = run_context_sweep(load_streams_19(), seeds, ctx_csv, resume=args.resume)
        summarize_context(df, ctx_json, seeds)
    if args.stage in ("latency", "all"):
        run_latency_bench(lat_json, k_ch=25)


if __name__ == "__main__":
    main()
