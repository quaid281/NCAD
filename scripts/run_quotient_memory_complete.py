#!/usr/bin/env python3
"""GPU completion suite & canonical ground-truth builder for Galilean Quotient Normal-Memory.

Strictly `[INV-FROZEN-DEV-ONLY]` — zero hyperparameter modifications.
Phases: `rand_dev19`, `rand_arch118`, `rand_holdout131`, `probes_latency`, `ground_truth`, `all`.
"""

from __future__ import annotations

import argparse, gc, glob, json, math, os, sys, time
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
from src.models.galilean_ljepa import galilean_prefix_center
from src.models.invariant_attractor import DEFAULT_WIN_LEN, QuotientGaussianControl, QuotientMultiscaleEncoder, QuotientScoreAttractor, galilean_window_center

from scripts.analyze_fluid_vs_sota import _dataset_breakdown
from scripts.audit_ops_and_macro_stats import compute_ops_fpr_metrics
from scripts.run_centered_sota_factorial import _time_b1_step
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _paired_tests, _record_scores, _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import REFS, SEEDS, SUITE_N, GalileanScorer, _holm, _lodo
from scripts.run_invariant_attractor_frozen_eval import ENC_BATCH, EXTRA_REFS, FrozenGem1Bundle, make_tr64_windows
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, _settling_time, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

REPORTS = ROOT / "reports"
RAND_ARM = "Control_QuotientGaussian_FrozenEnc"
STEP_T0, STEP_HORIZON = 600, 2 * W
FOCAL_MODELS = ("Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Gem1_FrozenEnc")
PAIR_METRICS = ("pauc_er_05", "pauc_er_01", "exact_pauc_05", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr")
SUMMARY_COLS = (*PAIR_METRICS, "n_params", "seed_time_s")
SUITE_CSVS = {"dev19": REPORTS / "quotient_rand_dev19.csv", "archive118": REPORTS / "quotient_rand_arch118.csv", "holdout131": REPORTS / "quotient_rand_holdout131.csv"}
PROBES_LAT_JSON = REPORTS / "quotient_memory_probes_latency.json"
GROUND_TRUTH_JSON = REPORTS / "quotient_memory_ground_truth.json"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    return int(obj) if isinstance(obj, np.integer) else (bool(obj) if isinstance(obj, np.bool_) else obj)


def _read_stream_csv(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"dataset": str, "channel": str})
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    return df


def _append_refs(frames: list[pd.DataFrame], streams: set[str], seen: set[str], specs: tuple[tuple[str, tuple[str, ...], str], ...]) -> list[str]:
    loaded: list[str] = []
    for pat, keep, prefix in specs:
        paths = sorted(glob.glob(str(ROOT / pat)))
        if not paths:
            continue
        ref = pd.concat([_read_stream_csv(p) for p in paths], ignore_index=True)
        sub = ref[ref["model"].isin(keep) & ref["stream"].isin(streams)].copy()
        sub["model"] = prefix + sub["model"].astype(str)
        sub = sub[~sub["model"].isin(seen)]
        if not sub.empty:
            frames.append(sub); seen.update(sub["model"].unique()); loaded.append(pat)
        del ref
    return loaded


class FrozenEncGaussianScorer:
    """0-epoch QuotientMultiscaleEncoder + fit_lift_scale + analytical QuotientGaussianControl."""

    def __init__(self, tr64: np.ndarray, k_ch: int, seed: int, device: torch.device) -> None:
        self.device = device
        torch.manual_seed(int(seed)); np.random.seed(int(seed))
        self.encoder = QuotientMultiscaleEncoder(input_dim=int(k_ch)).to(device).eval()
        self.n_params = int(sum(p.numel() for p in self.encoder.parameters()))
        with torch.inference_mode():
            tr_t = torch.from_numpy(np.ascontiguousarray(tr64[:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)).to(device)
            u_tr = torch.cat([self.encoder.encode_raw(galilean_window_center(tr_t[i : i + 512], DEFAULT_WIN_LEN)[0]).detach() for i in range(0, len(tr_t), 512)], dim=0)
            self.encoder.fit_lift_scale(u_tr)
            z_tr = self.encoder.lift_to_sphere(u_tr).detach().cpu()
        self.ctrl = QuotientGaussianControl().fit_latents(z_tr)

    @torch.inference_mode()
    def score_windows(self, windows: np.ndarray, batch_size: int = ENC_BATCH) -> np.ndarray:
        """Zero-copy trailing-64 slice + chunked GPU encode + exact float64 Mahalanobis score."""
        if len(windows) == 0:
            return np.empty(0, dtype=np.float32)
        w64 = windows[:, -DEFAULT_WIN_LEN:, :]
        self.encoder.eval()
        parts = [
            self.ctrl.score_latents(self.encoder(torch.from_numpy(np.ascontiguousarray(w64[i : i + batch_size], dtype=np.float32)).to(self.device), DEFAULT_WIN_LEN).detach().cpu())
            for i in range(0, len(w64), batch_size)
        ]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def run_rand_suite(suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device, *, resume: bool = True, max_streams: Optional[int] = None) -> pd.DataFrame:
    """Run 0-epoch `Control_QuotientGaussian_FrozenEnc` across Dev-19 / Archive-118 / Holdout-131."""
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    streams = streams[:max_streams] if max_streams is not None else streams
    rows: list[dict[str, Any]] = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        todo = [int(sd) for sd in seeds if (str(ds), str(ch), int(sd), RAND_ARM) not in done]
        if not todo:
            continue
        train, test, y = load_stream(ds, ch)
        sp, tr64 = _split_nominal_5block_post(train, test), make_tr64_windows(train)
        va_w, k_ch, t_nom = sp["post_w"][int(sp["offset_va"]) :], int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        for sd in todo:
            ts = time.perf_counter()
            sc = FrozenEncGaussianScorer(tr64, k_ch, sd, device)
            va_s, te_s = sc.score_windows(va_w), sc.score_windows(sp["te_w"])
            _record_scores(RAND_ARM, va_s, te_s, sp, ds, ch, k_ch, t_nom, sd, sc.n_params, float(time.perf_counter() - ts), y, cache, rows)
            done.add((str(ds), str(ch), sd, RAND_ARM))
            del sc, va_s, te_s
        del sp, tr64, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(f"[QRAND {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)", flush=True)
    return pd.DataFrame(rows)


def _synth_scenarios(seed: int, pre_sc: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    x1, y1 = generate_nominal_telemetry(3500, seed=seed * 100 + 11), np.zeros(3500, dtype=np.int64)
    for ep, t0 in enumerate((600, 1200, 1800, 2400, 3000)):
        x1[t0 : t0 + 12, [(2 * ep + j) % K_CHANNELS for j in range(3)]] += 5.0; y1[t0 : t0 + 12] = 1
    x2, y2 = generate_nominal_telemetry(4800, seed=seed * 100 + 33), np.zeros(4800, dtype=np.int64)
    for ep, t0 in enumerate((600, 2000, 3400)):
        c = (ep * 3) % K_CHANNELS
        x2[t0 : t0 + 800, c] += float(5.0 * pre_sc[c]); y2[t0 : t0 + 800] = 1
    x3, y3 = generate_nominal_telemetry(4800, seed=seed * 100 + 22), np.zeros(4800, dtype=np.int64)
    for ep, t0 in enumerate((600, 2000, 3400)):
        x3[t0 : t0 + 800] = np.roll(generate_nominal_telemetry(1600, seed=seed * 100 + 50 + ep)[::2], 1, axis=1); y3[t0 : t0 + 800] = 1
    return [("A1_impulse_12", x1, y1), ("A2_single_ch_dc_800", x2, y2), ("A3_freq_shift_800", x3, y3)]


def run_synthetic_probes(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Run K=9 synthetic Probes A + B1 + B2 across 5 Quotient arms + trained Galilean-JEPA."""
    a_rows, b1_rows, b2_rows, t0 = [], [], [], time.perf_counter()
    ratio = lambda lst: float(sum(u for u, _ in lst) / sum(v for _, v in lst)) if sum(v for _, v in lst) else float("nan")  # noqa: E731
    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        sp = _split_nominal_5block_post(train, generate_nominal_telemetry(W + 64, seed=sd * 100 + 2))
        n_fit = (len(train) - int(len(train) * 0.35)) - max(416, int(len(train) * 0.22))
        sd_tr = train[:n_fit].astype(np.float64).std(0)
        pre_sc = np.where(sd_tr < 1e-8, 1.0, np.maximum(sd_tr, 0.01))
        tr64, val64 = make_tr64_windows(train), np.ascontiguousarray(sp["val_mon_w"][:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)

        bundle = FrozenGem1Bundle(tr64, val64, K_CHANNELS, sd, device)
        rand_ctrl = FrozenEncGaussianScorer(tr64, K_CHANNELS, sd, device)
        gljepa = GalileanScorer(sp, K_CHANNELS, sd, device, target_mode="prefix", trained=True)
        params = {**bundle.params, RAND_ARM: rand_ctrl.n_params, "Galilean_LJEPA_Base_ZCA": gljepa.n_params}

        def score_six(win: np.ndarray) -> dict[str, np.ndarray]:
            out = bundle.score_all(win)
            out[RAND_ARM], out["Galilean_LJEPA_Base_ZCA"] = rand_ctrl.score_windows(win), gljepa.score_windows(win)
            return out

        cal: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for arm, vs_w in score_six(sp["post_w"][int(sp["offset_va"]) :]).items():
            v_s, _, _ = _series((vs_w, vs_w[:1]), sp["len_va"], W, "trailing")
            h = len(v_s) // 2
            cal[arm] = (v_s[:h], v_s[h + S :], float(_rate_threshold(v_s[:h], 0.005)))

        for sc_name, x_te, y_te in _synth_scenarios(sd, pre_sc):
            for arm, te_s in score_six(_split_nominal_5block_post(train, x_te)["te_w"]).items():
                _, t_s, tm = _series((te_s[:1], te_s), W, len(x_te), "trailing")
                y_tl = y_te[tm]
                segs, (c_, h_, tau) = _fast_segs(y_tl), cal[arm]
                meta = {
                    "scenario": sc_name, "seed": int(sd), "n_params": int(params[arm]), "tau_cal005": tau,
                    "onset_er_cal005": float(np.mean([float(np.any(t_s[a : min(b, a + S)] > tau)) for a, b in segs])),
                    "onset_recall_0_64_cal005": ratio([(int(np.sum(t_s[a : min(b, a + S)] > tau)), max(0, min(b, a + S) - a)) for a, b in segs]),
                    "plateau_recall_64_800_cal005": ratio([(int(np.sum(t_s[a + S : b] > tau)), max(0, b - (a + S))) for a, b in segs]),
                    "plateau_recall_320_800_cal005": ratio([(int(np.sum(t_s[a + W : b] > tau)), max(0, b - (a + W))) for a, b in segs]),
                }
                eval_curve_and_rules(meta, arm, c_, h_, t_s, y_tl, segs, int(sd), a_rows, include_spot=True)

        x_nom = generate_nominal_telemetry(3000, seed=sd * 100 + 66)
        sp_nom, sp_sh = _split_nominal_5block_post(train, x_nom), _split_nominal_5block_post(train, x_nom + (15.0 * pre_sc).astype(np.float32))
        te64 = np.ascontiguousarray(sp_nom["te_w"][:256], dtype=np.float64)
        probe_pair = np.concatenate([te64, te64 + 15.0], axis=0)
        x_b = generate_nominal_telemetry(STEP_T0 + STEP_HORIZON + 64, seed=sd * 100 + 77)
        prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            b64 = torch.from_numpy(probe_pair).to(device)
            q_cen, _ = galilean_window_center(b64, win_len=DEFAULT_WIN_LEN)
            f64_q = float((q_cen[:256] - q_cen[256:]).abs().max().item())
            c_out, t_out = galilean_prefix_center(b64[:, :C], b64[:, C:])
            f64_gl = max(float((c_out[:256] - c_out[256:]).abs().max().item()), float((t_out[:256] - t_out[256:]).abs().max().item()))
            pr_all, nom_all, sh_all = score_six(probe_pair.astype(np.float32)), score_six(sp_nom["te_w"]), score_six(sp_sh["te_w"])
            base_w = score_six(_split_nominal_5block_post(train, x_b)["te_w"])
            step_w = {}
            for amp in (5.0, 10.0):
                x_st = x_b.copy(); x_st[STEP_T0:] += (amp * pre_sc).astype(np.float32)
                step_w[amp] = score_six(_split_nominal_5block_post(train, x_st)["te_w"])
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev

        for arm, s_pr in pr_all.items():
            d_pr = np.abs(s_pr[:256] - s_pr[256:])
            abs_e, rel_e = float(d_pr.max()), float((d_pr / np.maximum(1.0, np.abs(s_pr[:256]))).max())
            tau = cal[arm][2]
            _, s0, _ = _series((nom_all[arm][:1], nom_all[arm]), W, len(x_nom), "trailing")
            _, s1, _ = _series((sh_all[arm][:1], sh_all[arm]), W, len(x_nom), "trailing")
            f0, f1, f64_e = float(np.mean(s0 > tau)), float(np.mean(s1 > tau)), (f64_gl if arm == "Galilean_LJEPA_Base_ZCA" else f64_q)
            if f64_e > 1e-13 or rel_e > 1e-4 or abs(f0 - f1) > 1e-3:
                raise AssertionError(f"Probe B1 failed {arm} sd={sd}: f64={f64_e:.2e}, rel={rel_e:.2e}, dfpr={f1 - f0:.6f}")
            b1_rows.append({"seed": int(sd), "model": arm, "tau_cal005": tau, "f64_center_err": f64_e, "shift15_abs_err_noTF32": abs_e, "shift15_rel_err_noTF32": rel_e, "fpr_nominal": f0, "fpr_post_shift15": f1, "delta_fpr_pp": 100.0 * (f1 - f0), "stream_max_abs_diff": float(np.max(np.abs(s0 - s1)))})

        base_s, tm = {}, None
        for arm, arr in base_w.items():
            _, base_s[arm], tm = _series((arr[:1], arr), W, len(x_b), "trailing")
        i0 = STEP_T0 - int(np.flatnonzero(tm)[0])
        for amp, st_all in step_w.items():
            for arm, arr in st_all.items():
                _, st_s, _ = _series((arr[:1], arr), W, len(x_b), "trailing")
                tau, w_eff = max(cal[arm][2], 1e-9), (W if arm == "Galilean_LJEPA_Base_ZCA" else DEFAULT_WIN_LEN)
                s_post, s_ref = st_s[i0 : i0 + STEP_HORIZON], base_s[arm][i0 : i0 + STEP_HORIZON]
                settle, sat = _settling_time(s_post, tau)
                r_post, r_ref, d_pw = float(np.mean(s_post[w_eff:] > tau)), float(np.mean(s_ref[w_eff:] > tau)), np.abs(s_post[w_eff:] - s_ref[w_eff:])
                b2_rows.append({
                    "seed": int(sd), "model": arm, "win_len": int(w_eff), "step_sigma": float(amp), "tau_cal005": tau,
                    "peak_score_to_cutoff": float(np.max(s_post) / tau), "recovery_steps": int(settle), "never_recovers": int(sat),
                    "fa_steps_total": int(np.sum(s_post > tau)), "fa_steps_in_64": int(np.sum(s_post[:S] > tau)),
                    "fa_steps_64_to_320": int(np.sum(s_post[S:W] > tau)), "fa_steps_post_64": int(np.sum(s_post[S:] > tau)),
                    "fa_steps_post_320": int(np.sum(s_post[W:] > tau)), "fa_steps_post_win": int(np.sum(s_post[w_eff:] > tau)),
                    "fa_steps_ref_post_win": int(np.sum(s_ref[w_eff:] > tau)), "fa_rate_post_win": r_post,
                    "fa_rate_ref_post_win": r_ref, "fa_rate_diff_post_win_pp": 100.0 * (r_post - r_ref),
                    "fa_steps_nominal_ref": int(np.sum(s_ref > tau)),
                    "post_64_max_abs_diff_vs_ref": float(np.max(np.abs(s_post[S:] - s_ref[S:]))),
                    "post_320_max_abs_diff_vs_ref": float(np.max(np.abs(s_post[W:] - s_ref[W:]))),
                    "post_win_max_abs_diff_vs_ref": float(d_pw.max()),
                    "post_win_max_rel_diff_vs_ref": float((d_pw / np.maximum(1.0, np.abs(s_ref[w_eff:]))).max()),
                })
        print(f"[PROBES] seed={sd} done ({time.perf_counter() - t0:.1f}s)", flush=True)
        del bundle, rand_ctrl, gljepa; gc.collect()

    df_a, df_b1, df_b2 = pd.DataFrame(a_rows), pd.DataFrame(b1_rows), pd.DataFrame(b2_rows)
    spot_pr = df_a[df_a["rule"] == "SPOT"][["scenario", "seed", "model", "pr_auc"]]
    a_cols = ["event_recall", "onset_er_cal005", "onset_recall_0_64_cal005", "plateau_recall_64_800_cal005", "plateau_recall_320_800_cal005", "f1", "pr_auc", "pauc_er_05", "pauc_er_01", "test_fpr", "hold_fpr", "n_params"]
    probe_a = {r: df_a[df_a["rule"] == r].drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["scenario", "seed", "model"], how="left").groupby(["scenario", "model"], as_index=False)[[c for c in a_cols if c in df_a]].mean().to_dict("records") for r in ("cal0.005", "SPOT")}
    b1_num = [c for c in df_b1.select_dtypes("number").columns if c != "seed"]
    b2_num = [c for c in df_b2.select_dtypes("number").columns if c not in ("seed", "step_sigma", "win_len")]
    return {
        "meta": {"seeds": list(seeds), "k_channels": K_CHANNELS, "step_horizon": STEP_HORIZON, "elapsed_s": round(time.perf_counter() - t0, 2)},
        "probe_a": probe_a,
        "probe_b1_offset15": {"agg_max": df_b1.groupby("model", as_index=False)[b1_num].max().to_dict("records"), "agg_mean": df_b1.groupby("model", as_index=False)[b1_num].mean().to_dict("records"), "per_seed": b1_rows},
        "probe_b2_step": {"agg_mean": df_b2.groupby(["model", "win_len", "step_sigma"], as_index=False)[b2_num].mean().to_dict("records"), "per_seed": b2_rows},
    }


def run_latency_profile(device: torch.device) -> dict[str, Any]:
    """Profile exact batch-1 causal inference latency & VRAM on GECCO (K=9) + import centered SOTA rows."""
    train, test, _ = load_stream("GECCO", "water_quality")
    sp, tr64, k_ch = _split_nominal_5block_post(train, test), make_tr64_windows(train), int(train.shape[1])
    x64_np = np.ascontiguousarray(sp["te_w"][:1, -DEFAULT_WIN_LEN:, :], dtype=np.float32)
    del train, test, sp

    ref_sc = FrozenEncGaussianScorer(tr64[:128], k_ch, 42, torch.device("cpu"))

    def _build(name: str, dev: torch.device):
        torch.manual_seed(42); x64 = torch.from_numpy(x64_np).to(dev)
        if name in ("Control_QuotientGaussian", "Control_QuotientGaussian_FrozenEnc"):
            enc = QuotientMultiscaleEncoder(input_dim=k_ch).to(dev).eval()
            enc.u_mean.copy_(ref_sc.encoder.u_mean.to(dev)); enc.u_rms.copy_(ref_sc.encoder.u_rms.to(dev)); enc.scale_fitted.fill_(True)
            n_p = int(sum(p.numel() for p in enc.parameters()))
            return enc, (lambda: float(ref_sc.ctrl.score_latents(enc(x64, DEFAULT_WIN_LEN).detach().cpu())[0])), n_p, (0 if name.endswith("FrozenEnc") else n_p)
        m = QuotientScoreAttractor(input_dim=k_ch, win_len=DEFAULT_WIN_LEN).to(dev).eval()
        m.encoder.u_mean.copy_(ref_sc.encoder.u_mean.to(dev)); m.encoder.u_rms.copy_(ref_sc.encoder.u_rms.to(dev)); m.encoder.scale_fitted.fill_(True)
        return m, (lambda: float(m.score_latents(m.encoder(x64, DEFAULT_WIN_LEN)).item())), m.n_params, ((m.n_params - m.encoder_params) if name == "Gem1_FrozenEnc" else m.n_params)

    records, cpu_dev = [], torch.device("cpu")
    if device.type == "cuda":
        _ = torch.linalg.matrix_norm(torch.randn(16, 16, device=device) @ torch.randn(16, 16, device=device))
        torch.cuda.synchronize(device)
    for name in ("Control_QuotientGaussian", "Control_QuotientGaussian_FrozenEnc", "Gem1_QuotientScoreAttractor", "Gem1_FrozenEnc"):
        rec: dict[str, Any] = {"model": name, "stream": "GECCO:water_quality", "k_channels": k_ch, "win_len": DEFAULT_WIN_LEN}
        if device.type == "cuda":
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(device)
            base_b = int(torch.cuda.memory_allocated(device)); torch.cuda.reset_peak_memory_stats(device)
            obj, fn, n_p, t_p = _build(name, device)
            st_g = _time_b1_step(fn, device, warmup=50, n_mean=300, n_dist=200)
            peak_b = int(torch.cuda.max_memory_allocated(device))
            rec.update({"n_params": n_p, "trained_params": t_p, "gpu_peak_allocated_mb": round(peak_b / 2**20, 3), "gpu_peak_delta_mb": round(max(0, peak_b - base_b) / 2**20, 3), **{f"gpu_{k}": round(v, 4) for k, v in st_g.items()}})
            del obj, fn
        prev_th = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            obj_c, fn_c, n_p, t_p = _build(name, cpu_dev)
            rec.setdefault("n_params", n_p); rec.setdefault("trained_params", t_p)
            rec.update({f"cpu_1t_{k}": round(v, 4) for k, v in _time_b1_step(fn_c, cpu_dev, warmup=15, n_mean=60, n_dist=40).items()})
            del obj_c, fn_c
        finally:
            torch.set_num_threads(prev_th)
        records.append(rec)
    imp = REPORTS / "centered_sota_summary.json"
    imported = json.loads(imp.read_text(encoding="utf-8"))["latency_memory_k9"]["models"] if imp.exists() else []
    return {"stream": "GECCO:water_quality", "k_channels": k_ch, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "quotient_models": records, "imported_reference_models": imported, "models": records + imported}


def _load_merged_suite(suite: str) -> tuple[pd.DataFrame, dict[str, float], list[str]]:
    primaries = [REPORTS / f"invariant_attractor_{'arch118' if suite == 'archive118' else 'holdout131'}.csv", SUITE_CSVS[suite]]
    frames, loaded, seen = [], [], set()
    for p in primaries:
        if not p.exists():
            raise FileNotFoundError(f"Required CSV missing: {p}")
        df = _read_stream_csv(p); frames.append(df); seen.update(df["model"].unique()); loaded.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    streams = set(frames[0]["stream"].unique())
    loaded.extend(_append_refs(frames, streams, seen, EXTRA_REFS[suite] + REFS[suite]))
    full = pd.concat(frames, ignore_index=True)
    nc_ser = full.dropna(subset=["n_cal"]).groupby("stream")["n_cal"]
    if int(nc_ser.nunique().max()) != 1 or len(nc_ser) != len(streams):
        raise RuntimeError(f"Inconsistent or incomplete n_cal map in {suite}.")
    return full, {str(k): float(v) for k, v in nc_ser.first().to_dict().items()}, loaded


def _full_contrasts(s_avg: pd.DataFrame, all_models: list[str]) -> list[dict[str, Any]]:
    rows = _paired_tests(s_avg, list(FOCAL_MODELS), {f: [m for m in all_models if m != f] for f in FOCAL_MODELS}, metrics=PAIR_METRICS)
    for key in {(r["focal"], r["metric"]) for r in rows}:
        grp = [r for r in rows if (r["focal"], r["metric"]) == key]
        for r, ph in zip(grp, _holm([float(g["p_wilcoxon"]) for g in grp])):
            r["p_holm"] = float(ph)
    return rows


def _summarize_suite_gt(suite: str, df: pd.DataFrame, ncal_map: dict[str, float], loaded: list[str]) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    out, sa_map = {"meta": {"n_streams_expected": SUITE_N[suite], "loaded_refs": loaded}, "rules": {}}, {}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule); s_avg["n_cal"] = s_avg["stream"].map(ncal_map); sa_map[rule] = s_avg
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        tbl["n_ranking_streams"] = tbl["model"].map(s_avg.dropna(subset=["pauc_er_05"]).groupby("model")["stream"].nunique().to_dict())
        tbl = tbl.sort_values("pauc_er_05", ascending=False)
        all_models = tbl["model"].tolist()
        per_ds, macro = _dataset_breakdown(s_avg, all_models)
        blk: dict[str, Any] = {
            "overall": tbl.to_dict("records"), ("macro9" if suite == "archive118" else "macro3"): macro.to_dict("records"),
            "per_dataset": per_ds.to_dict("records"), "ops_fpr_reliability": compute_ops_fpr_metrics(s_avg, tuple(all_models)),
            "contrasts": _full_contrasts(s_avg, all_models),
        }
        if suite == "archive118":
            ex = s_avg[s_avg["dataset"] != "SMAP"].groupby("model", as_index=False)[cols].mean()
            ex["n_streams"] = ex["model"].map(s_avg[s_avg["dataset"] != "SMAP"].groupby("model")["stream"].nunique().to_dict())
            ge = s_avg[s_avg["dataset"] == "GECCO"][["model", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr"]]
            blk["ex_smap"], blk["gecco"] = ex.sort_values("pauc_er_05", ascending=False).to_dict("records"), ge.sort_values("test_fpr").to_dict("records")
            blk["lodo"] = {f: _lodo(s_avg, f, [m for m in all_models if m != f]) for f in FOCAL_MODELS[:2]}
        else:
            for gkey, ds_set in (("ecg_125", ("MITDB", "SVDB")), ("cicids_6", ("cicids",))):
                sub_g = s_avg[s_avg["dataset"].isin(ds_set)]
                gtbl = sub_g.groupby("model", as_index=False)[cols].mean().sort_values("pauc_er_05", ascending=False)
                gtbl["n_streams"] = gtbl["model"].map(sub_g.groupby("model")["stream"].nunique().to_dict())
                blk[gkey] = gtbl.to_dict("records")
        out["rules"][rule] = blk
    return out, sa_map


def _summarize_dev19_gt() -> dict[str, Any]:
    d3 = json.loads((REPORTS / "invariant_attractor_dev19_3seed.json").read_text(encoding="utf-8"))
    dab = json.loads((REPORTS / "invariant_attractor_dev19_ablation.json").read_text(encoding="utf-8"))
    df_rand = _read_stream_csv(SUITE_CSVS["dev19"])
    frames, seen = [df_rand], set(df_rand["model"].unique())
    _append_refs(frames, set(df_rand["stream"].unique()), seen, (("reports/galilean_ljepa_dev19.csv", ("Galilean_LJEPA_Prefix", "Galilean_LJEPA_Untrained_Rand"), ""),) + REFS["dev19"])
    df_dev = pd.concat(frames, ignore_index=True)
    rules_out: dict[str, Any] = {}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df_dev, rule)
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        csv_tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        csv_tbl["n_streams"] = csv_tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        d3_rows = list(d3["rules"][rule]); d3_seen = {r["model"] for r in d3_rows}
        merged = sorted(d3_rows + [r for r in csv_tbl.to_dict("records") if r["model"] not in d3_seen], key=lambda r: float(r.get("pauc_er_05") or -1.0), reverse=True)
        rules_out[rule] = {
            "overall": merged,
            "per_seed": list(d3["per_seed"][rule]) + df_rand[df_rand["rule"] == rule].groupby(["model", "seed"], as_index=False)[["pauc_er_05", "pauc_er_01", "event_recall", "test_fpr"]].mean().to_dict("records"),
            "per_dataset": list(d3["per_dataset"][rule]) + s_avg[s_avg["model"] == RAND_ARM].groupby(["dataset", "model"], as_index=False)[["pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "test_fpr"]].mean().to_dict("records"),
            "gem1_3seed_contrasts": d3["contrasts"][rule],
        }
    return {"meta": {"n_streams": 19, "seeds": list(SEEDS), "parity": d3.get("parity")}, "rules": rules_out, "gem23_ablation_seed42": dab.get("part_b_dev19"), "synthetic_part_a_cpu_ref": dab.get("part_a_synthetic")}


def build_ground_truth_json() -> dict[str, Any]:
    df_a, nc_a, ld_a = _load_merged_suite("archive118")
    df_h, nc_h, ld_h = _load_merged_suite("holdout131")
    arch_gt, sa_a = _summarize_suite_gt("archive118", df_a, nc_a, ld_a)
    hold_gt, sa_h = _summarize_suite_gt("holdout131", df_h, nc_h, ld_h)
    pooled_ops = {r: compute_ops_fpr_metrics(pd.concat([sa_a[r], sa_h[r]], ignore_index=True), tuple(sorted(set(sa_a[r]["model"].unique()) & set(sa_h[r]["model"].unique())))) for r in ("cal0.005", "SPOT")}
    probes_lat = json.loads(PROBES_LAT_JSON.read_text(encoding="utf-8")) if PROBES_LAT_JSON.exists() else None
    payload = _sanitize_json({
        "meta": {"paradigm": "Galilean Quotient Normal-Memory (Option B, non-NCAD)", "seeds": list(SEEDS), "win_len": DEFAULT_WIN_LEN, "n_boot": 4000, "focals": list(FOCAL_MODELS), "quotient_arms": ["Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Gem1_FrozenEnc", RAND_ARM, "Gem1_Untrained_DSM"]},
        "dev19": _summarize_dev19_gt(), "archive118": arch_gt, "holdout131": hold_gt,
        "pooled_249_ops_fpr": pooled_ops, "probes_and_latency": probes_lat,
    })
    atomic_write_json(payload, GROUND_TRUTH_JSON)
    print(f"\n[GROUND-TRUTH] Saved canonical master JSON -> {GROUND_TRUTH_JSON}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=("rand_dev19", "rand_arch118", "rand_holdout131", "probes_latency", "latency_only", "ground_truth", "all"), default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true"); ap.add_argument("--max-streams", type=int, default=None)
    args = ap.parse_args()
    device, seeds, resume = torch.device("cuda" if torch.cuda.is_available() else "cpu"), tuple(int(s) for s in args.seeds), not bool(args.no_resume)
    phases = ("rand_dev19", "rand_arch118", "rand_holdout131", "probes_latency", "ground_truth") if args.phase == "all" else (args.phase,)
    print(f"[QUOTIENT-COMPLETE] device={device} phases={phases} seeds={seeds} resume={resume}", flush=True)
    for ph in phases:
        if ph in ("rand_dev19", "rand_arch118", "rand_holdout131"):
            su = {"rand_dev19": "dev19", "rand_arch118": "archive118", "rand_holdout131": "holdout131"}[ph]
            run_rand_suite(su, SUITE_CSVS[su], seeds, device, resume=resume, max_streams=args.max_streams)
        elif ph in ("probes_latency", "latency_only"):
            cur = json.loads(PROBES_LAT_JSON.read_text(encoding="utf-8")) if (ph == "latency_only" and PROBES_LAT_JSON.exists()) else {}
            sp_res = cur["synthetic_probes"] if (ph == "latency_only" and "synthetic_probes" in cur) else run_synthetic_probes(seeds, device)
            res = _sanitize_json({"meta": {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "seeds": list(seeds), "win_len": DEFAULT_WIN_LEN}, "synthetic_probes": sp_res, "latency_memory_k9": run_latency_profile(device)})
            atomic_write_json(res, PROBES_LAT_JSON); print(f"[PROBES+LATENCY] Saved -> {PROBES_LAT_JSON}", flush=True)
        elif ph == "ground_truth":
            build_ground_truth_json()


if __name__ == "__main__":
    main()
