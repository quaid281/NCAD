#!/usr/bin/env python3
"""R8 End-to-End Streaming Latency Benchmark for Laminar-JEPA-Lite + 128-Monitor Rel.-Trans. Panel.

Separates:
  1. Network forward pass only (`net_only_ms`).
  2. Stage 1-2 pipeline: standardization + ring buffer + forward + 96x96 ZCA + Eq. (4) blend (`stage1_2_ms`).
  3. Full Stage 1-4 Rel.-Trans. end-to-end pipeline: Stage 1-2 + 128-monitor expansion +
     single-step clamped IIR baseline update + 128x128 peer-attention matvec + softmax saliency
     + threshold gate (`full_reltrans_ms`), plus exact persistent state memory (`KB`).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_laminar_paired_benchmarks import C, W
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from src.models._jepa_utils import whiten_residuals
from src.models.laminar_lite import LaminarJEPALiteModel, LaminarLiteEncoder

CHANNEL_COUNTS = (5, 9, 25, 38, 55, 72)


def _benchmark_reltrans_device(
    k_ch: int, dev_label: str, device: torch.device, n_threads: int | None
) -> dict[str, Any]:
    prev_threads = torch.get_num_threads()
    if n_threads is not None:
        torch.set_num_threads(n_threads)
    try:
        torch.manual_seed(42)
        enc = LaminarLiteEncoder(k_ch, latent_dim=32, filters=48, tcn_layers=4, proj_dim=64)
        model = LaminarJEPALiteModel(enc, latent_dim=32, predictor_hidden_dim=64, num_horizons=3).to(device)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        model.precision_fitted.fill_(True)
        model.precision_matrix.copy_(torch.eye(96, device=device))
        mu_ch = np.zeros((1, k_ch), dtype=np.float32)
        sc_ch = np.ones((1, k_ch), dtype=np.float32)
        w_blend = np.ones((1, 3, 32), dtype=np.float32)
        rms_raw = np.ones((1, 3, 32), dtype=np.float32)

        # Panel state (128 monitors)
        beta = 0.985
        one_m_beta = 1.0 - beta
        b_state = np.ones((1, 128), dtype=np.float32)
        b0 = np.ones((1, 128), dtype=np.float32)
        tau_drift = np.full((1, 128), 2.0, dtype=np.float32)
        w_peer = np.full((128, 128), 1.0 / 128.0, dtype=np.float32)
        tau_peer = np.full((1, 128), 0.5, dtype=np.float32)
        r_drift = np.ones((1, 128), dtype=np.float32)
        th_995 = 3.2

        bsz = 64 if device.type == "cuda" else 1
        n_iters = 100 if device.type == "cuda" else 120
        raw_step_batch = np.random.default_rng(42).standard_normal((bsz, W, k_ch)).astype(np.float32)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        # Warmup
        with torch.inference_mode():
            for _ in range(15):
                x_t = torch.from_numpy(raw_step_batch).to(device)
                _ = model.forward(x_t[:, :C], x_t[:, C:])

        # 1. Network-only latency
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(n_iters):
                x_t = torch.from_numpy(raw_step_batch).to(device)
                _, _, _, zp, zt = model.forward(x_t[:, :C], x_t[:, C:])
                _ = zp - zt
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        net_ms = 1000.0 * (time.perf_counter() - t0) / (n_iters * bsz)

        # 2. Stage 1-2 latency (standardize + ring + forward + ZCA + Eq. 4 blend)
        ring = np.zeros((W, k_ch), dtype=np.float32)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(n_iters):
                if bsz == 1:
                    ring[:-1] = ring[1:]
                    ring[-1] = (raw_step_batch[0, -1] - mu_ch[0]) / sc_ch[0]
                    win_std = ring[None, :, :]
                else:
                    win_std = (raw_step_batch - mu_ch[:, None, :]) / sc_ch[:, None, :]
                x_t = torch.from_numpy(np.ascontiguousarray(win_std)).to(device)
                _, _, _, zp, zt = model.forward(x_t[:, :C], x_t[:, C:])
                assert zt is not None
                raw_r = zt - zp
                flat_r = raw_r.reshape(bsz, 96) - model.residual_mean
                white_r = whiten_residuals(flat_r, model.precision_matrix).reshape(bsz, 3, 32)
                ew = w_blend * white_r.detach().cpu().numpy() + (1.0 - w_blend) * (raw_r.detach().cpu().numpy() / rms_raw)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        s12_ms = 1000.0 * (time.perf_counter() - t1) / (n_iters * bsz)

        # 3. Full Stage 1-4 Rel.-Trans. latency (incl. 128-mon. expansion, clamped IIR, 128x128 peer matvec, softmax)
        ring = np.zeros((W, k_ch), dtype=np.float32)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(n_iters):
                if bsz == 1:
                    ring[:-1] = ring[1:]
                    ring[-1] = (raw_step_batch[0, -1] - mu_ch[0]) / sc_ch[0]
                    win_std = ring[None, :, :]
                else:
                    win_std = (raw_step_batch - mu_ch[:, None, :]) / sc_ch[:, None, :]
                x_t = torch.from_numpy(np.ascontiguousarray(win_std)).to(device)
                _, _, _, zp, zt = model.forward(x_t[:, :C], x_t[:, C:])
                assert zt is not None
                raw_r = zt - zp
                flat_r = raw_r.reshape(bsz, 96) - model.residual_mean
                white_r = whiten_residuals(flat_r, model.precision_matrix).reshape(bsz, 3, 32)
                ew = w_blend * white_r.detach().cpu().numpy() + (1.0 - w_blend) * (raw_r.detach().cpu().numpy() / rms_raw)

                d = np.concatenate([np.abs(ew).reshape(bsz, 96), np.abs(ew.mean(axis=1))], axis=1)
                d_adj = np.maximum(0.0, d - (b_state - b0))
                b_state = beta * b_state + one_m_beta * np.minimum(d[-1:], tau_drift)
                u = np.maximum(0.0, d_adj - (d_adj @ w_peer.T) - tau_peer) * r_drift
                e2 = u * u
                l2 = np.sqrt(np.maximum(e2.sum(axis=-1), 1e-6))
                c_rms = (l2 / np.sqrt(128.0))[..., None] + 1e-6
                z = np.abs(u) / (0.5 * c_rms)
                z -= z.max(axis=-1, keepdims=True)
                w_sal = np.exp(z)
                w_sal /= w_sal.sum(axis=-1, keepdims=True)
                score = 0.5 * l2 + 0.5 * np.sqrt(np.maximum(128.0 * (w_sal * e2).sum(axis=-1), 1e-6))
                _ = score > th_995
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        full_ms = 1000.0 * (time.perf_counter() - t2) / (n_iters * bsz)

        # Persistent stream state: ring (W*K*4) + mu/sc (2*K*4) + ZCA (96*96*4 + 96*4) + blend (2*96*4) + RelTrans (128*128*4 + 5*128*4)
        state_kb = (W * k_ch * 4 + 2 * k_ch * 4 + 96 * 96 * 4 + 96 * 4 + 2 * 96 * 4 + 128 * 128 * 4 + 5 * 128 * 4) / 1024.0
        return {
            "device_profile": dev_label,
            "batch_mode": bsz,
            "k_channels": k_ch,
            "dyadic_active": bool(k_ch >= 25),
            "params": int(n_params),
            "net_only_ms": round(net_ms, 4),
            "stage1_2_ms": round(s12_ms, 4),
            "full_reltrans_ms": round(full_ms, 4),
            "panel_overhead_ms": round(max(0.0, full_ms - s12_ms), 4),
            "throughput_win_per_s": round(1000.0 / max(full_ms, 1e-6), 1),
            "stream_state_kb": round(state_kb, 2),
        }
    finally:
        torch.set_num_threads(prev_threads)


def main() -> None:
    rep = ROOT / "reports"
    rows: list[dict[str, Any]] = []
    profiles: list[tuple[str, torch.device, int | None]] = [
        ("cpu_1thread", torch.device("cpu"), 1),
        ("cpu_8thread", torch.device("cpu"), 8),
    ]
    if torch.cuda.is_available():
        profiles.append(("gpu_cuda_b64", torch.device("cuda"), None))

    for dev_label, dev, n_th in profiles:
        for k_ch in CHANNEL_COUNTS:
            rec = _benchmark_reltrans_device(k_ch, dev_label, dev, n_th)
            rows.append(rec)
            print(f"[R8-LAT] {dev_label} K={k_ch:2d}: net={rec['net_only_ms']:.3f}ms full={rec['full_reltrans_ms']:.3f}ms ({rec['throughput_win_per_s']:.1f} win/s) state={rec['stream_state_kb']:.1f}KB", flush=True)

    df = pd.DataFrame(rows)
    atomic_write_csv(df, rep / "r8_reltrans_latency.csv")
    atomic_write_json({"latency_rows": rows}, rep / "r8_reltrans_latency.json")


if __name__ == "__main__":
    main()
