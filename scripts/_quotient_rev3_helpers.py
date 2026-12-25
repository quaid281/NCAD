"""Shared primitives, Experiment B latency/step probes, Experiment C Probe S3, and cluster stats."""

from __future__ import annotations

import gc
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.data_loader import DataLoader
from src.models.invariant_attractor import (
    DEFAULT_WIN_LEN,
    QuotientGaussianControl,
    QuotientMultiscaleEncoder,
    QuotientScoreAttractor,
    galilean_window_center,
)

from scripts._quotient_rev_models import ENC_BATCH, PrecisionMemory, lift_pre_sphere_latents
from scripts.run_centered_sota_factorial import _time_b1_step
from scripts.run_fluid_v2_dev19_bakeoff import _paired_tests, _record_scores
from scripts.run_galilean_ljepa_frozen_eval import _holm
from scripts.run_invariant_attractor_frozen_eval import MAX_TR_WIN, make_tr64_windows
from scripts.run_laminar_paired_benchmarks import S, W, _standardize_arrays, load_stream
from scripts.run_quotient_memory_complete import STEP_HORIZON, STEP_T0
from scripts.run_quotient_reviewer_ablations import PAIR_METRICS
from scripts.run_spectral_ns_envelope_probes import (
    K_CHANNELS,
    T_TRAIN_NOM,
    _settling_time,
    generate_nominal_telemetry,
)
from scripts.tnnls_revision.common_eval import _rate_threshold, _series
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DEFAULT_U: float = 1e-3
WINDOW_GRID: tuple[int, ...] = (32, 64, 128, 256)
THEORETICAL_CEILING_1E3: float = 1.0 / math.sqrt(DEFAULT_U)


def make_tr_windows(train: np.ndarray, win_len: int = DEFAULT_WIN_LEN, max_tr_win: int = MAX_TR_WIN) -> np.ndarray:
    """Extract strictly X_fit windows of length `win_len` matching `make_tr64_windows` at W=64."""
    if int(win_len) == DEFAULT_WIN_LEN and int(max_tr_win) == MAX_TR_WIN:
        return make_tr64_windows(train)
    n_tot = len(train)
    n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))
    tr_s = _standardize_arrays(train[:n_fit])[0]
    w_len = int(win_len)
    step = max(1, (len(tr_s) - w_len) // int(max_tr_win))
    tr_w = DataLoader.create_windows(tr_s, w_len, step=step, copy=False)
    if len(tr_w) > int(max_tr_win):
        tr_w = tr_w[np.linspace(0, len(tr_w) - 1, int(max_tr_win), dtype=int)]
    return np.ascontiguousarray(tr_w, dtype=np.float32)


def fit_scale_norm_resolvent(
    z_tr: torch.Tensor, *, mode: str = "fixed", u_or_alpha: float = DEFAULT_U
) -> tuple[PrecisionMemory, dict[str, float]]:
    """Fit exact float64 precision under fixed, scale_norm (alpha*tr/D), or trace_norm (u*tr) damping.

    ``mode`` selects the resolvent operator by default; prefix it with ``ridge:`` for Ridge.
    """
    precision, _, mode = mode.rpartition(":")
    z64 = z_tr.detach().to(device="cpu", dtype=torch.float64)
    d_dim = int(z64.shape[1])
    zc = z64 - z64.mean(dim=0)
    cov = (zc.T @ zc) / float(max(len(zc) - 1, 1))
    evals = torch.clamp(torch.linalg.eigvalsh(0.5 * (cov + cov.T)), min=0.0)
    tr_val = float(evals.sum().item())
    tr_over_d = tr_val / float(max(d_dim, 1))
    if mode == "fixed":
        u_eff = float(u_or_alpha)
    elif mode == "scale_norm":
        u_eff = max(float(u_or_alpha) * tr_over_d, 1e-12)
    elif mode == "trace_norm":
        u_eff = max(float(u_or_alpha) * tr_val, 1e-12)
    else:
        raise ValueError(f"Unknown resolvent scaling mode '{mode}'.")
    mem = PrecisionMemory(precision or "resolvent", reg=u_eff).fit_latents(z_tr)
    return mem, {"cov_trace": tr_val, "cov_trace_over_d": tr_over_d, "reg_u_eff": u_eff, "latent_dim": float(d_dim)}


def fit_shared_vicreg_encoder(
    tr_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
    win_len: int = DEFAULT_WIN_LEN,
    *,
    vicreg_epochs: int = 6,
    center: bool = True,
    pool_mode: str = "full7",
) -> tuple[QuotientScoreAttractor, float]:
    """Train ONE VICReg encoder (`dsm_epochs=0`), bitwise identical to `GeomPrecBundle` at W=64."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = QuotientScoreAttractor(
        input_dim=int(k_ch), win_len=int(win_len), center=bool(center), pool_mode=str(pool_mode)
    ).to(device)
    model.fit_nominal(tr_w, val_windows=None, seed=int(seed), vicreg_epochs=int(vicreg_epochs), dsm_epochs=0)
    return model, float(time.perf_counter() - t0)


@torch.inference_mode()
def encode_pre_sphere_std(
    model: QuotientScoreAttractor,
    windows: np.ndarray,
    device: torch.device,
    win_len: int = DEFAULT_WIN_LEN,
    batch_size: int = ENC_BATCH,
    *,
    center: bool | None = None,
) -> torch.Tensor:
    """Extract standardized pre-sphere latents `u_t^s in R^{31}` identically to `GeomPrecBundle`."""
    if len(windows) == 0:
        return torch.empty((0, model.latent_dim - 1), dtype=torch.float32)
    w_sl = windows[:, -int(win_len) :, :]
    enc = model.encoder
    use_center = bool(getattr(enc, "center", True)) if center is None else bool(center)
    enc.eval()
    chunks: list[torch.Tensor] = []
    for i in range(0, len(w_sl), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(w_sl[i : i + batch_size], dtype=np.float32)).to(device)
        xt, _ = galilean_window_center(xb, win_len=int(win_len), center=use_center)
        chunks.append(((enc.encode_raw(xt) - enc.u_mean) / enc.u_rms).detach().cpu())
    return torch.cat(chunks, dim=0)


def lift_dict(u_s: torch.Tensor) -> dict[str, torch.Tensor]:
    g_no, g_unit, g_quot = lift_pre_sphere_latents(u_s)
    return {"NoSphere": g_no, "UnitSphere": g_unit, "QuotSphere": g_quot}


def record_with_diag(
    arm: str, va_s: np.ndarray, te_s: np.ndarray, diag: dict[str, float],
    sp: dict[str, Any], ds: str, ch: str, k_ch: int, t_nom: int, sd: int,
    n_params: int, dt: float, y: np.ndarray, cache: dict[str, Any], rows: list[dict[str, Any]],
) -> None:
    n_before = len(rows)
    _record_scores(arm, va_s, te_s, sp, ds, ch, k_ch, t_nom, sd, n_params, dt, y, cache, rows)
    max_va = float(np.max(va_s)) if len(va_s) else float("nan")
    max_te = float(np.max(te_s)) if len(te_s) else float("nan")
    extra = {**diag, "max_score_va": max_va, "max_score_te": max_te, "max_score_all": max(max_va, max_te)}
    for r in rows[n_before:]:
        r.update(extra)


# --------------------------------------------------------------------------------------------
# Experiment B Auxiliary: Batch-1 GPU/CPU-1T Latency (K=9) + Synthetic W-1 Step Recovery
# --------------------------------------------------------------------------------------------
def run_exp_b_latency_and_step(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Batch-1 GPU/CPU-1T latency (K=9 GECCO) + 3-seed synthetic step recovery at W-1."""
    train, test, _ = load_stream("GECCO", "water_quality")
    sp, k_ch = _split_nominal_5block_post(train, test), int(train.shape[1])
    te_one = np.ascontiguousarray(sp["te_w"][:1], dtype=np.float32)
    tr_by_w = {w_len: make_tr_windows(train, w_len)[:128] for w_len in WINDOW_GRID}
    del train, test, sp

    lat_rows: list[dict[str, Any]] = []
    cpu_dev = torch.device("cpu")
    if device.type == "cuda":
        _ = torch.randn(16, 16, device=device) @ torch.randn(16, 16, device=device)
        torch.cuda.synchronize(device)

    for w_len in WINDOW_GRID:
        xw_np = np.ascontiguousarray(te_one[:, -w_len:, :], dtype=np.float32)
        torch.manual_seed(42)
        ref_enc = QuotientMultiscaleEncoder(input_dim=k_ch).to(cpu_dev).eval()
        with torch.inference_mode():
            u_r = ref_enc.encode_raw(galilean_window_center(torch.from_numpy(tr_by_w[w_len]), w_len)[0])
            ref_enc.fit_lift_scale(u_r)
            ctrl = QuotientGaussianControl(reg=DEFAULT_U).fit_latents(ref_enc.lift_to_sphere(u_r))
        rec: dict[str, Any] = {
            "model": f"QuotZCA_W{w_len}", "win_len": int(w_len), "receptive_field": 43,
            "w_lt_rf": bool(w_len < 43), "exact_step_recovery_horizon": int(w_len - 1),
            "stream": "GECCO:water_quality", "k_channels": k_ch,
            "n_params": int(sum(p.numel() for p in ref_enc.parameters())),
        }
        if device.type == "cuda":
            enc_g = QuotientMultiscaleEncoder(input_dim=k_ch).to(device).eval()
            enc_g.load_state_dict(ref_enc.state_dict())
            xw_g = torch.from_numpy(xw_np).to(device)
            st_g = _time_b1_step(lambda: float(ctrl.score_latents(enc_g(xw_g, w_len).detach().cpu())[0]), device, warmup=50, n_mean=300, n_dist=200)
            rec.update({f"gpu_{k}": round(v, 4) for k, v in st_g.items()})
            del enc_g, xw_g
        prev_th = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            xw_c = torch.from_numpy(xw_np)
            st_c = _time_b1_step(lambda: float(ctrl.score_latents(ref_enc(xw_c, w_len))[0]), cpu_dev, warmup=15, n_mean=60, n_dist=40)
            rec.update({f"cpu_1t_{k}": round(v, 4) for k, v in st_c.items()})
        finally:
            torch.set_num_threads(prev_th)
        lat_rows.append(rec)
        del ref_enc, ctrl

    step_rows: list[dict[str, Any]] = []
    for sd in seeds:
        tr_s = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        x_b = generate_nominal_telemetry(STEP_T0 + STEP_HORIZON + 64, seed=sd * 100 + 77)
        sp_b = _split_nominal_5block_post(tr_s, x_b)
        n_fit = (len(tr_s) - int(len(tr_s) * 0.35)) - max(416, int(len(tr_s) * 0.22))
        sd_tr = tr_s[:n_fit].astype(np.float64).std(0)
        pre_sc = np.where(sd_tr < 1e-8, 1.0, np.maximum(sd_tr, 0.01))
        sp_st = {
            amp: _split_nominal_5block_post(
                tr_s, x_b + np.where(np.arange(len(x_b))[:, None] >= STEP_T0, amp * pre_sc, 0.0).astype(np.float32)
            )
            for amp in (5.0, 10.0)
        }
        va_w = sp_b["post_w"][int(sp_b["offset_va"]) :]
        for w_len in WINDOW_GRID:
            tr_w = make_tr_windows(tr_s, w_len)
            model, _ = fit_shared_vicreg_encoder(tr_w, K_CHANNELS, sd, device, win_len=w_len)
            z_tr = lift_dict(encode_pre_sphere_std(model, tr_w, device, win_len=w_len))["QuotSphere"]
            mem, _ = fit_scale_norm_resolvent(z_tr, mode="fixed", u_or_alpha=DEFAULT_U)
            prev_tf = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
            try:
                torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
                va_sc = mem.score_latents(lift_dict(encode_pre_sphere_std(model, va_w, device, win_len=w_len))["QuotSphere"])
                v_s, _, _ = _series((va_sc, va_sc[:1]), sp_b["len_va"], W, "trailing")
                tau = max(float(_rate_threshold(v_s[: len(v_s) // 2], 0.005)), 1e-9)
                b_sc = mem.score_latents(lift_dict(encode_pre_sphere_std(model, sp_b["te_w"], device, win_len=w_len))["QuotSphere"])
                _, base_s, tm = _series((b_sc[:1], b_sc), W, len(x_b), "trailing")
                i0 = STEP_T0 - int(np.flatnonzero(tm)[0])
                for amp in (5.0, 10.0):
                    st_sc = mem.score_latents(lift_dict(encode_pre_sphere_std(model, sp_st[amp]["te_w"], device, win_len=w_len))["QuotSphere"])
                    _, st_s, _ = _series((st_sc[:1], st_sc), W, len(x_b), "trailing")
                    s_post, s_ref = st_s[i0 : i0 + STEP_HORIZON], base_s[i0 : i0 + STEP_HORIZON]
                    settle, sat = _settling_time(s_post, tau)
                    h_rec = w_len - 1
                    step_rows.append({
                        "seed": int(sd), "win_len": int(w_len), "step_sigma": float(amp), "horizon_w_minus_1": int(h_rec),
                        "recovery_steps": int(settle), "never_recovers": int(sat),
                        "fa_steps_in_horizon": int(np.sum(s_post[:h_rec] > tau)),
                        "fa_steps_post_horizon": int(np.sum(s_post[h_rec:] > tau)),
                        "fa_steps_ref_post_horizon": int(np.sum(s_ref[h_rec:] > tau)),
                        "abs_diff_at_w_minus_2": float(abs(s_post[h_rec - 1] - s_ref[h_rec - 1])),
                        "max_abs_diff_post_w_minus_1": float(np.max(np.abs(s_post[h_rec:] - s_ref[h_rec:]))),
                    })
            finally:
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev_tf
            del model, mem
        gc.collect()
    df_st = pd.DataFrame(step_rows)
    s_cols = [c for c in df_st.select_dtypes("number").columns if c not in ("seed", "win_len", "step_sigma")]
    return {
        "latency_k9": lat_rows,
        "step_recovery_agg": df_st.groupby(["win_len", "step_sigma"], as_index=False)[s_cols].mean().to_dict("records"),
        "step_recovery_max_err": {int(k): float(v) for k, v in df_st.groupby("win_len")["max_abs_diff_post_w_minus_1"].max().items()},
    }


# --------------------------------------------------------------------------------------------
# Experiment C: Probe S3 Perturbation-Geometry Consistency (Ambient vs Renorm vs Pre-Sphere)
# --------------------------------------------------------------------------------------------
def _mean_lift_jacobian(u_tr: torch.Tensor) -> torch.Tensor:
    """Mean Jacobian E[d psi / d u] in R^{32 x 31} of inverse-gnomonic lift."""
    u64 = u_tr.detach().to(device="cpu", dtype=torch.float64)
    d_u = int(u64.shape[1])
    ext = torch.cat([u64, torch.full((len(u64), 1), math.sqrt(float(d_u)), dtype=torch.float64)], dim=-1)
    r = torch.linalg.norm(ext, dim=-1, keepdim=True).clamp_min(1e-12)
    z = ext / r
    eye_col = torch.zeros((d_u + 1, d_u), dtype=torch.float64)
    eye_col[:d_u, :d_u] = torch.eye(d_u, dtype=torch.float64)
    inv_r_mean = float((1.0 / r).mean().item())
    zz_mean = (z.unsqueeze(2) * (z[:, :d_u] / r).unsqueeze(1)).mean(dim=0)
    return inv_r_mean * eye_col - zz_mean


def run_exp_c_probe_s3(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Compare ambient Euclidean vs sphere-renormalized vs pre-sphere tangent perturbations on Probe S3."""
    prec_arms = (
        ("Resolvent_ZCA", "resolvent"), ("Ridge_Mahalanobis", "ridge"),
        ("Ledoit_Wolf", "ledoit_wolf"), ("Truncated_Pinv", "truncated_pinv"), ("Euclidean", "euclidean"),
    )
    rows: list[dict[str, Any]] = []
    geom_diag: list[dict[str, Any]] = []

    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        x_te = generate_nominal_telemetry(3500, seed=sd * 100 + 11)
        sp, tr64 = _split_nominal_5block_post(train, x_te), make_tr64_windows(train)
        model, _ = fit_shared_vicreg_encoder(tr64, K_CHANNELS, sd, device, win_len=DEFAULT_WIN_LEN)
        u_tr = encode_pre_sphere_std(model, tr64, device)
        u_va = encode_pre_sphere_std(model, sp["post_w"][int(sp["offset_va"]) :], device)
        u_te = encode_pre_sphere_std(model, sp["te_w"], device)
        z_tr, z_va, z_te = lift_dict(u_tr)["QuotSphere"], lift_dict(u_va)["QuotSphere"], lift_dict(u_te)["QuotSphere"]

        z64 = z_tr.to(torch.float64)
        zbar = z64.mean(0)
        zhat = zbar / torch.linalg.norm(zbar).clamp_min(1e-12)
        cov = ((z64 - zbar).T @ (z64 - zbar)) / float(len(z64) - 1)
        ev, vec = torch.linalg.eigh(0.5 * (cov + cov.T))
        ev_d, vec_d = torch.clamp(ev, min=0.0).flip(0), vec.flip(1)
        j_bar = _mean_lift_jacobian(u_tr)
        j_pinv = torch.linalg.pinv(j_bar)

        def _pullback_unit(v_col: torch.Tensor) -> torch.Tensor:
            du = j_pinv @ v_col.to(torch.float64)
            return (du / max(float(torch.linalg.norm(j_bar @ du).item()), 1e-12)).to(torch.float32)

        v1, v10, v31 = vec_d[:, 0].to(torch.float32), vec_d[:, 9].to(torch.float32), vec_d[:, 30].to(torch.float32)
        du1, du10, du31 = _pullback_unit(vec_d[:, 0]), _pullback_unit(vec_d[:, 9]), _pullback_unit(vec_d[:, 30])
        mems = {name: PrecisionMemory(mode, DEFAULT_U).fit_latents(z_tr) for name, mode in prec_arms}
        cal = {}
        for name, _ in prec_arms:
            va_sc = mems[name].score_latents(z_va)
            v_s, _, _ = _series((va_sc, va_sc[:1]), sp["len_va"], W, "trailing")
            h = len(v_s) // 2
            cal[name] = (v_s[:h], v_s[h + S :])

        _, _, tm = _series((np.zeros(1, np.float32), np.zeros(len(z_te), np.float32)), W, len(x_te), "trailing")
        t_start = int(np.flatnonzero(tm)[0])
        y_te, ep_mask = np.zeros(len(x_te), dtype=np.int64), np.zeros(len(z_te), dtype=bool)
        for t0 in (600, 1200, 1800, 2400, 3000):
            y_te[t0 : t0 + 12] = 1
            ep_mask[t0 - t_start : t0 - t_start + 12] = True
        y_tl, segs = y_te[tm], _fast_segs(y_te[tm])

        scenarios = [
            ("S3a_TopEig_v1_3p5sig", float(3.5 * math.sqrt(float(ev_d[0]))), v1, du1, 0.0, None, None),
            ("S3b_MidEig_v10_0p15", 0.15, v10, du10, 0.0, None, None),
            ("S3c_NullEig_v31_0p08", 0.08, v31, du31, 0.0, None, None),
            ("S3d_NullDrift_v31_0p04_plus_v10", 0.15, v10, du10, 0.04, v31, du31),
            ("S3e_NullDrift_v31_0p08_plus_v10", 0.15, v10, du10, 0.08, v31, du31),
        ]
        for sc_name, d_a, va_v, dua_v, d_b, vb_v, dub_v in scenarios:
            z_amb = z_te.clone()
            if vb_v is not None:
                z_amb = z_amb + (d_b * vb_v).unsqueeze(0)
            z_amb[ep_mask] = z_amb[ep_mask] + (d_a * va_v).unsqueeze(0)
            z_ren = F.normalize(z_amb, p=2, dim=-1, eps=1e-12)
            u_tan = u_te.clone()
            if dub_v is not None:
                u_tan = u_tan + (d_b * dub_v).unsqueeze(0)
            u_tan[ep_mask] = u_tan[ep_mask] + (d_a * dua_v).unsqueeze(0)
            z_tan = lift_dict(u_tan)["QuotSphere"]

            for gname, z_mod in (("ambient_euclidean", z_amb), ("sphere_renormalized", z_ren), ("pre_sphere_tangent", z_tan)):
                dz = (z_mod[ep_mask] - z_te[ep_mask]).to(torch.float64)
                geom_diag.append({
                    "seed": int(sd), "scenario": sc_name, "perturbation": gname,
                    "max_norm_err_from_1": float((torch.linalg.norm(z_mod.to(torch.float64), dim=-1) - 1.0).abs().max().item()),
                    "ep_mean_disp_l2": float(torch.linalg.norm(dz, dim=-1).mean().item()),
                    "ep_cos_with_target_v": float((dz @ va_v.to(torch.float64) / torch.linalg.norm(dz, dim=-1).clamp_min(1e-12)).mean().item()),
                    "target_v_radial_cos": float(abs(torch.dot(va_v.to(torch.float64), zhat).item())),
                })
                for name, _ in prec_arms:
                    te_s = mems[name].score_latents(z_mod)
                    _, t_s, _ = _series((te_s[:1], te_s), W, len(x_te), "trailing")
                    c_, h_ = cal[name]
                    eval_curve_and_rules({"perturbation": gname, "scenario": sc_name, "seed": int(sd)}, name, c_, h_, t_s, y_tl, segs, int(sd), rows, include_spot=True)
        del model; gc.collect()

    df = pd.DataFrame(rows)
    spot_pr = df[df["rule"] == "SPOT"][["perturbation", "scenario", "seed", "model", "pr_auc"]]
    cols = ["pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr"]
    by_rule = {
        r: df[df["rule"] == r].drop(columns=["pr_auc"], errors="ignore")
        .merge(spot_pr, on=["perturbation", "scenario", "seed", "model"], how="left")
        .groupby(["perturbation", "scenario", "model"], as_index=False)[[c for c in cols if c in df]].mean().to_dict("records")
        for r in ("cal0.005", "SPOT")
    }
    df_gd = pd.DataFrame(geom_diag)
    gd_cols = [c for c in df_gd.select_dtypes("number").columns if c != "seed"]
    parity: dict[str, Any] = {"checked": False}
    ref_p = REPORTS / "quotient_reviewer_ablations.json"
    if ref_p.exists():
        ref_rows = json.loads(ref_p.read_text(encoding="utf-8"))["suite3_synthetic_probes"]["S3_subspace_precision"]["rules"]["cal0.005"]
        ref_map = {(r["scenario"], r["model"]): r for r in ref_rows}
        amb_rows = [r for r in by_rule["cal0.005"] if r["perturbation"] == "ambient_euclidean"]
        diffs = [abs(float(r[k]) - float(ref_map[(r["scenario"], r["model"])][k])) for r in amb_rows for k in ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr") if (r["scenario"], r["model"]) in ref_map]
        parity = {"checked": True, "n_cells": len(diffs), "max_abs_diff": max(diffs) if diffs else float("nan")}
    return {
        "parity_ambient_vs_rev2": parity,
        "geometry_diagnostics": df_gd.groupby(["perturbation", "scenario"], as_index=False)[gd_cols].mean().to_dict("records"),
        "rules": by_rule,
    }


# --------------------------------------------------------------------------------------------
# Paired Wilcoxon/Holm + Hierarchical Dataset-Clustered Sign-Flip & Bootstrap Contrasts
# --------------------------------------------------------------------------------------------
def hier_cluster_stats(diffs: np.ndarray, datasets: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict[str, Any]:
    uniq = sorted(set(str(d) for d in datasets))
    groups = [diffs[datasets == g] for g in uniq]
    ds_means = np.array([float(g.mean()) for g in groups], dtype=np.float64)
    g_cnt, obs_ds = len(uniq), float(ds_means.mean())
    if g_cnt <= 14:
        grid = np.array(list(itertools.product((-1.0, 1.0), repeat=g_cnt)), dtype=np.float64)
        p_sf = float(np.mean(np.abs((grid * ds_means[None, :]).mean(axis=1)) >= abs(obs_ds) - 1e-12))
    else:
        signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(8000, g_cnt))
        p_sf = float(np.mean(np.abs((signs * ds_means[None, :]).mean(axis=1)) >= abs(obs_ds) - 1e-12))
    rng = np.random.default_rng(seed)
    ds_draws = rng.integers(0, g_cnt, size=(n_boot, g_cnt))
    s_means, s_ns = np.empty((n_boot, g_cnt)), np.empty((n_boot, g_cnt))
    for gi, arr in enumerate(groups):
        mask = ds_draws == gi
        if (cnt := int(mask.sum())):
            s_means[mask] = arr[rng.integers(0, len(arr), size=(cnt, len(arr)))].mean(axis=1)
            s_ns[mask] = float(len(arr))
    boot_unw, boot_pool = s_means.mean(axis=1), (s_means * s_ns).sum(axis=1) / s_ns.sum(axis=1)
    return {
        "n_datasets": g_cnt, "dataset_unweighted_mean_diff": obs_ds,
        "hier_boot_unw_ci95": [float(np.percentile(boot_unw, 2.5)), float(np.percentile(boot_unw, 97.5))],
        "hier_boot_pooled_ci95": [float(np.percentile(boot_pool, 2.5)), float(np.percentile(boot_pool, 97.5))],
        "p_cluster_signflip": p_sf, "n_datasets_positive": int(np.sum(ds_means > 0.0)),
    }


def contrasts_full(s_avg: pd.DataFrame, focals: list[str], comps_map: dict[str, list[str]]) -> list[dict[str, Any]]:
    rows = _paired_tests(s_avg, focals, comps_map, metrics=PAIR_METRICS)
    for key in {(r["focal"], r["metric"]) for r in rows}:
        grp = [r for r in rows if (r["focal"], r["metric"]) == key]
        for r, ph in zip(grp, _holm([float(g["p_wilcoxon"]) for g in grp])):
            r["p_holm"] = float(ph)
            r["family_size"] = len(grp)
    by_m = {m: s_avg[s_avg["model"] == m].set_index("stream") for m in s_avg["model"].unique()}
    for r in rows:
        fdf, cdf = by_m[r["focal"]], by_m[r["comparator"]]
        common = fdf.index.intersection(cdf.index)
        a, b = fdf.loc[common, r["metric"]].to_numpy(float), cdf.loc[common, r["metric"]].to_numpy(float)
        ds = fdf.loc[common, "dataset"].to_numpy(str)
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 2:
            r.update(hier_cluster_stats(a[ok] - b[ok], ds[ok]))
    return rows
