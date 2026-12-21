"""Suite 3: Four targeted synthetic stress probes for the IEEE TNNLS Major Revision.

All probes run across 3 seeds {42, 123, 456} on K=9 coupled telemetry matching
`reports/quotient_memory_probes_latency.json`:
  - Probe S1: Amplitude sweep `a in {0, 0.25, 0.5, 1, 2, 5, 10}` (NoSphere / UnitSphere / QuotientSphere)
  - Probe S2: Bimodal Gaussian `0.5 N(-a, s^2) + 0.5 N(+a, s^2)` (`a=4, s=0.5`) DSM stationary-point counterexample
  - Probe S3: High-variance (`v_1`) vs mid (`v_10`) vs near-null (`v_31`) subspace anomaly & drift probe
  - Probe S4: Published `NCAD` (`W=320`) on exact Probes A1, A2, A3 (post-320 plateau recall), B1 (+15s), B2
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
from src.config import CSMConfig
from src.engine.builder import build_encoder
from src.models.encoders.tcn_encoder import contrastive_loss
from src.models.invariant_attractor import (
    DEFAULT_WIN_LEN,
    DenoisingScoreMLP,
    QuotientGaussianControl,
    QuotientScoreAttractor,
    galilean_window_center,
)
from src.models.losses.anomaly_injector import AnomalyInjectionConfig, ContextualAnomalyInjector

from scripts._quotient_rev_models import (
    ENC_BATCH,
    GeomPrecBundle,
    PrecisionMemory,
    lift_pre_sphere_latents,
)
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import C, S, W
from scripts.run_quotient_memory_complete import STEP_HORIZON, STEP_T0, _synth_scenarios
from scripts.run_spectral_ns_envelope_probes import (
    K_CHANNELS,
    T_TRAIN_NOM,
    _settling_time,
    generate_nominal_telemetry,
)
from scripts.tnnls_revision.common_eval import _rate_threshold, _series
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

AMPLITUDE_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)


def _cal_split_trailing(va_scores: np.ndarray, len_va: int) -> tuple[np.ndarray, np.ndarray, float]:
    v_s, _, _ = _series((va_scores, va_scores[:1]), len_va, W, "trailing")
    h = len(v_s) // 2
    return v_s[:h], v_s[h + S :], float(_rate_threshold(v_s[:h], 0.005))


# --------------------------------------------------------------------------------------------
# Probe S1: Amplitude Sweep (Flatline a=0 through 10x Surge)
# --------------------------------------------------------------------------------------------
def run_probe_s1_amplitude(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    geom_arms = ("Geom_NoSphere_Resolvent", "Geom_UnitSphere_Resolvent", "Geom_QuotientSphere_Resolvent")
    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        sp = _split_nominal_5block_post(train, generate_nominal_telemetry(W + 64, seed=sd * 100 + 2))
        tr64 = make_tr64_windows(train)
        bundle = GeomPrecBundle(tr64, K_CHANNELS, sd, device)
        va_all = bundle.score_all(sp["post_w"][int(sp["offset_va"]) :])
        taus = {arm: _cal_split_trailing(va_all[arm], sp["len_va"])[2] for arm in geom_arms}

        x_nom = generate_nominal_telemetry(3000, seed=sd * 100 + 66)
        te64 = np.ascontiguousarray(_split_nominal_5block_post(train, x_nom)["te_w"][:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)
        x_cen, _ = galilean_window_center(torch.from_numpy(te64), win_len=DEFAULT_WIN_LEN)

        for amp in AMPLITUDE_GRID:
            x_a = (float(amp) * x_cen).numpy().astype(np.float32)
            in_rms = float(np.sqrt(np.mean(x_a.astype(np.float64) ** 2, axis=(1, 2))).mean())
            u_s = bundle.encode_pre_sphere_std(x_a, batch_size=ENC_BATCH)
            g_no, g_unit, g_quot = lift_pre_sphere_latents(u_s)
            u_norm = float(torch.linalg.norm(u_s, dim=-1).mean().item())
            lat_deg = float(np.degrees(np.arcsin(np.clip(g_quot[:, -1].numpy(), -1.0, 1.0))).mean())
            lat_map = {"Geom_NoSphere_Resolvent": g_no, "Geom_UnitSphere_Resolvent": g_unit, "Geom_QuotientSphere_Resolvent": g_quot}
            for arm in geom_arms:
                sc = bundle.mems[arm].score_latents(lat_map[arm])
                tau = max(taus[arm], 1e-9)
                rows.append({
                    "seed": int(sd), "amplitude": float(amp), "model": arm, "input_rms": in_rms,
                    "pre_sphere_norm_mean": u_norm, "latitude_deg_mean": lat_deg,
                    "tau_cal005": tau, "score_mean": float(np.mean(sc)), "score_median": float(np.median(sc)),
                    "norm_score_mean": float(np.mean(sc) / tau), "norm_score_median": float(np.median(sc) / tau),
                    "alarm_rate_cal005": float(np.mean(sc > tau)),
                })
        del bundle; gc.collect()

    df = pd.DataFrame(rows)
    num_cols = [c for c in df.select_dtypes("number").columns if c not in ("seed", "amplitude")]
    agg = df.groupby(["model", "amplitude"], as_index=False)[num_cols].mean()
    return {"amplitude_grid": list(AMPLITUDE_GRID), "agg_mean": agg.to_dict("records"), "per_seed": rows}


# --------------------------------------------------------------------------------------------
# Probe S2: Bimodal Gaussian DSM Stationary-Point Counterexample (a=4.0, s=0.5)
# --------------------------------------------------------------------------------------------
def _exact_bimodal_score_norm(x: np.ndarray, a: float, s: float, sigma: float) -> np.ndarray:
    """Exact ||grad_x log p_sigma(x)||_2 for 0.5 N(-a e_1, s^2 I) + 0.5 N(+a e_1, s^2 I)."""
    v = s * s + sigma * sigma
    x64 = x.astype(np.float64, copy=False)
    grad = -x64 / v
    grad[:, 0] = (-x64[:, 0] + a * np.tanh(a * x64[:, 0] / v)) / v
    return np.linalg.norm(grad, axis=-1).astype(np.float32)


def _fit_dsm_mlp(
    z_tr: torch.Tensor, z_val: torch.Tensor, seed: int, device: torch.device,
    sigma_min: float, sigma_max: float, epochs: int = 100,
) -> DenoisingScoreMLP:
    torch.manual_seed(int(seed))
    snet = DenoisingScoreMLP(latent_dim=int(z_tr.shape[1]), hidden_dim=64, sigma_min=sigma_min, sigma_max=sigma_max).to(device)
    opt = optim.AdamW(snet.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = torch.Generator(device=device).manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))
    zt, zv = z_tr.to(device), z_val.to(device)
    best_loss, best_sd = float("inf"), {k: v.detach().cpu().clone() for k, v in snet.state_dict().items()}
    for ep in range(epochs):
        snet.train()
        perm = torch.from_numpy(np_rng.permutation(len(zt))).to(device)
        for i in range(0, len(perm), 128):
            loss = snet.dsm_loss(zt[perm[i : i + 128]], rng=rng)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(snet.parameters(), 1.0); opt.step()
        sched.step()
        snet.eval()
        with torch.inference_mode():
            vr = torch.Generator(device=device).manual_seed(int(seed) + 7919)
            vl = float(snet.dsm_loss(zv, rng=vr).item())
        if ep == 0 or vl < best_loss:
            best_loss = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in snet.state_dict().items()}
    snet.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    return snet.eval()


def _eval_dsm_norm(snet: DenoisingScoreMLP, z: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.inference_mode():
        zd = z.to(device)
        sig = torch.full((len(zd), 1), snet.sigma_min, dtype=zd.dtype, device=device)
        return torch.linalg.norm(snet.score(zd, sig), dim=-1).detach().cpu().numpy().astype(np.float32)


def run_probe_s2_bimodal_dsm(seeds: tuple[int, ...], device: torch.device, a: float = 4.0, s: float = 0.5) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    d_lat = 32
    for sd in seeds:
        rng = np.random.default_rng(int(sd) * 100 + 202)

        def _sample_bimodal(n: int, dim: int) -> np.ndarray:
            signs = rng.choice([-1.0, 1.0], size=(n, 1))
            x = rng.normal(0.0, s, size=(n, dim))
            x[:, 0:1] += signs * a
            return x.astype(np.float32)

        # (A0) Exact 2D bimodal Gaussian (0.5 N(-a e_1, s^2 I_2) + 0.5 N(+a e_1, s^2 I_2)) — exact DSM score recovery
        x2_tr, x2_cal, x2_nom = _sample_bimodal(2048, 2), _sample_bimodal(1024, 2), _sample_bimodal(1024, 2)
        x2_mc = np.array([[-a, 0.0], [a, 0.0]], dtype=np.float32)
        x2_m0 = np.zeros((32, 2), dtype=np.float32)
        x2_mcl = rng.normal(0.0, s, size=(512, 2)).astype(np.float32)
        x2_o2 = np.array([[-2.0 * a, 0.0], [2.0 * a, 0.0]], dtype=np.float32)
        x2_ocl = rng.normal(0.0, s, size=(512, 2)).astype(np.float32); x2_ocl[:, 0] += rng.choice([-2.0 * a, 2.0 * a], size=512)
        probes_r2 = {"nominal_modes": x2_nom, "mode_centers": x2_mc, "midpoint_exact_0": x2_m0, "midpoint_cloud": x2_mcl, "outer_exact_2a": x2_o2, "outer_cloud_2a": x2_ocl}
        dsm2 = _fit_dsm_mlp(torch.from_numpy(x2_tr), torch.from_numpy(x2_cal[:256]), sd, device, 0.15, 2.50, epochs=120)
        zca2 = QuotientGaussianControl(reg=1e-3).fit_latents(torch.from_numpy(x2_tr))
        for mname, fn in (
            ("Exact_Analytical_Score_R2", lambda arr: _exact_bimodal_score_norm(arr, a, s, 0.15)),
            ("Quotient_DSM_R2", lambda arr: _eval_dsm_norm(dsm2, torch.from_numpy(arr), device)),
            ("Quotient_ZCA_R2", lambda arr: zca2.score_latents(torch.from_numpy(arr))),
        ):
            tau = float(_rate_threshold(fn(x2_cal), 0.005))
            vals = {k: fn(v) for k, v in probes_r2.items()}
            rows.append({
                "seed": int(sd), "regime": "latent_R2", "model": mname, "tau_cal005": tau,
                **{f"mean_{k}": float(np.mean(v)) for k, v in vals.items()},
                **{f"alarm_{k}": float(np.mean(v > tau)) for k, v in vals.items()},
                "ratio_mid0_to_outer2a": float(np.mean(vals["midpoint_exact_0"]) / max(float(np.mean(vals["outer_exact_2a"])), 1e-9)),
                "ratio_midcloud_to_outercloud": float(np.mean(vals["midpoint_cloud"]) / max(float(np.mean(vals["outer_cloud_2a"])), 1e-9)),
            })
        del dsm2

        # (A) Flat latent R^32 bimodal mixture (default sigma_max=0.30 AND wide sigma_max=3.0 + analytical + ZCA)
        x_tr, x_cal, x_nom = _sample_bimodal(1536, d_lat), _sample_bimodal(1024, d_lat), _sample_bimodal(1024, d_lat)
        x_mode_c = np.zeros((64, d_lat), dtype=np.float32); x_mode_c[:32, 0], x_mode_c[32:, 0] = -a, a
        x_mid0 = np.zeros((64, d_lat), dtype=np.float32)
        x_mid_cl = rng.normal(0.0, s, size=(512, d_lat)).astype(np.float32)
        x_out2a = np.zeros((64, d_lat), dtype=np.float32); x_out2a[:32, 0], x_out2a[32:, 0] = -2.0 * a, 2.0 * a
        x_out_cl = rng.normal(0.0, s, size=(512, d_lat)).astype(np.float32)
        x_out_cl[:, 0] += rng.choice([-2.0 * a, 2.0 * a], size=512)
        probes_r32 = {
            "nominal_modes": x_nom, "mode_centers": x_mode_c, "midpoint_exact_0": x_mid0,
            "midpoint_cloud": x_mid_cl, "outer_exact_2a": x_out2a, "outer_cloud_2a": x_out_cl,
        }
        dsm_def = _fit_dsm_mlp(torch.from_numpy(x_tr), torch.from_numpy(x_cal[:256]), sd, device, 0.05, 0.30, epochs=100)
        dsm_wide = _fit_dsm_mlp(torch.from_numpy(x_tr), torch.from_numpy(x_cal[:256]), sd, device, 0.05, 3.00, epochs=120)
        zca_r32 = QuotientGaussianControl(reg=1e-3).fit_latents(torch.from_numpy(x_tr))

        scorers_r32 = {
            "Exact_Analytical_Score": lambda arr: _exact_bimodal_score_norm(arr, a, s, 0.05),
            "Quotient_DSM_default_sig030": lambda arr: _eval_dsm_norm(dsm_def, torch.from_numpy(arr), device),
            "Quotient_DSM_bridged_sig300": lambda arr: _eval_dsm_norm(dsm_wide, torch.from_numpy(arr), device),
            "Quotient_ZCA_R32": lambda arr: zca_r32.score_latents(torch.from_numpy(arr)),
        }
        for mname, fn in scorers_r32.items():
            tau = float(_rate_threshold(fn(x_cal), 0.005))
            vals = {k: fn(v) for k, v in probes_r32.items()}
            rows.append({
                "seed": int(sd), "regime": "latent_R32", "model": mname, "tau_cal005": tau,
                **{f"mean_{k}": float(np.mean(v)) for k, v in vals.items()},
                **{f"alarm_{k}": float(np.mean(v > tau)) for k, v in vals.items()},
                "ratio_mid0_to_outer2a": float(np.mean(vals["midpoint_exact_0"]) / max(float(np.mean(vals["outer_exact_2a"])), 1e-9)),
                "ratio_midcloud_to_outercloud": float(np.mean(vals["midpoint_cloud"]) / max(float(np.mean(vals["outer_cloud_2a"])), 1e-9)),
            })

        # (B) End-to-end K=9 bimodal telemetry (two opposite-polarity dynamic modes +/-a vs midpoint 0 vs outer +/-2a)
        t_w = np.arange(DEFAULT_WIN_LEN, dtype=np.float32)
        wave = np.sin(2.0 * math.pi * t_w / 16.0)
        wave = (wave - wave.mean()).astype(np.float32)
        dir_k = np.array([1.0, -1.0, 0.5, -0.5, 0.8, -0.8, 0.3, -0.3, 0.6], dtype=np.float32)
        dir_k /= float(np.linalg.norm(dir_k))
        pat = np.outer(wave, dir_k)  # (64, 9) exact zero-mean unit-direction template

        def _make_win(n: int, amps: list[float]) -> np.ndarray:
            al = rng.choice(amps, size=(n, 1, 1)).astype(np.float32)
            return (al * pat[None, :, :] + rng.normal(0.0, s, size=(n, DEFAULT_WIN_LEN, K_CHANNELS)).astype(np.float32))

        w_tr, w_val, w_cal = _make_win(1536, [-a, a]), _make_win(256, [-a, a]), _make_win(1024, [-a, a])
        probes_tel = {
            "nominal_modes": _make_win(512, [-a, a]), "mode_centers": np.stack([-a * pat, a * pat], axis=0),
            "midpoint_exact_0": np.zeros((16, DEFAULT_WIN_LEN, K_CHANNELS), dtype=np.float32),
            "midpoint_cloud": _make_win(512, [0.0]),
            "outer_exact_2a": np.stack([-2.0 * a * pat, 2.0 * a * pat], axis=0),
            "outer_cloud_2a": _make_win(512, [-2.0 * a, 2.0 * a]),
        }
        torch.manual_seed(int(sd)); np.random.seed(int(sd))
        qa = QuotientScoreAttractor(input_dim=K_CHANNELS, win_len=DEFAULT_WIN_LEN).to(device)
        qa.fit_nominal(w_tr, w_val, seed=int(sd), vicreg_epochs=6, dsm_epochs=60)
        qzca = QuotientGaussianControl(reg=1e-3).fit_latents(qa.encode_windows(w_tr, batch_size=ENC_BATCH))
        for mname, fn in (
            ("Quotient_DSM_Telemetry_S31", lambda w: qa.score_windows(w, batch_size=ENC_BATCH)),
            ("Quotient_ZCA_Telemetry_S31", lambda w: qzca.score_latents(qa.encode_windows(w, batch_size=ENC_BATCH))),
        ):
            tau = float(_rate_threshold(fn(w_cal), 0.005))
            vals = {k: fn(v) for k, v in probes_tel.items()}
            rows.append({
                "seed": int(sd), "regime": "telemetry_S31", "model": mname, "tau_cal005": tau,
                **{f"mean_{k}": float(np.mean(v)) for k, v in vals.items()},
                **{f"alarm_{k}": float(np.mean(v > tau)) for k, v in vals.items()},
                "ratio_mid0_to_outer2a": float(np.mean(vals["midpoint_exact_0"]) / max(float(np.mean(vals["outer_exact_2a"])), 1e-9)),
                "ratio_midcloud_to_outercloud": float(np.mean(vals["midpoint_cloud"]) / max(float(np.mean(vals["outer_cloud_2a"])), 1e-9)),
            })
        del dsm_def, dsm_wide, qa; gc.collect()

    df = pd.DataFrame(rows)
    num_cols = [c for c in df.select_dtypes("number").columns if c != "seed"]
    agg = df.groupby(["regime", "model"], as_index=False)[num_cols].mean()
    return {"params": {"a": a, "s": s, "latent_dim": d_lat}, "agg_mean": agg.to_dict("records"), "per_seed": rows}


# --------------------------------------------------------------------------------------------
# Probe S3: High-Variance (v_1) vs Mid (v_10) vs Near-Null (v_31) Subspace Anomaly & Drift Probe
# --------------------------------------------------------------------------------------------
def run_probe_s3_subspace(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    prec_arms = (
        ("Resolvent_ZCA", "resolvent"),
        ("Ridge_Mahalanobis", "ridge"),
        ("Ledoit_Wolf", "ledoit_wolf"),
        ("Truncated_Pinv", "truncated_pinv"),
        ("Euclidean", "euclidean"),
    )
    rows: list[dict[str, Any]] = []
    spec_rows: list[dict[str, Any]] = []

    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        x_te = generate_nominal_telemetry(3500, seed=sd * 100 + 11)
        sp = _split_nominal_5block_post(train, x_te)
        tr64 = make_tr64_windows(train)
        bundle = GeomPrecBundle(tr64, K_CHANNELS, sd, device)
        _, _, z_tr = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(tr64, batch_size=ENC_BATCH))
        _, _, z_va = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(sp["post_w"][int(sp["offset_va"]) :], batch_size=ENC_BATCH))
        _, _, z_te = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(sp["te_w"], batch_size=ENC_BATCH))

        z64 = z_tr.to(torch.float64)
        cov = ((z64 - z64.mean(0)).T @ (z64 - z64.mean(0))) / float(len(z64) - 1)
        evals, evecs = torch.linalg.eigh(0.5 * (cov + cov.T))
        ev_desc = torch.clamp(evals, min=0.0).flip(0)
        vec_desc = evecs.flip(1)  # columns are v_1 .. v_32 in descending eigenvalue order
        v1 = vec_desc[:, 0].to(torch.float32)
        v10 = vec_desc[:, 9].to(torch.float32)
        v31 = vec_desc[:, 30].to(torch.float32)
        lam1, lam10, lam31, lam32 = float(ev_desc[0]), float(ev_desc[9]), float(ev_desc[30]), float(ev_desc[31])

        mems = {name: PrecisionMemory(mode, 1e-3).fit_latents(z_tr) for name, mode in prec_arms}
        cal = {name: _cal_split_trailing(mems[name].score_latents(z_va), sp["len_va"]) for name, _ in prec_arms}
        for name, _ in prec_arms:
            w = mems[name].weights_desc_
            assert w is not None
            spec_rows.append({
                "seed": int(sd), "model": name, "lambda_1": lam1, "lambda_10": lam10,
                "lambda_31": lam31, "lambda_32": lam32, "lw_shrinkage": mems[name].lw_shrinkage_,
                "w_1": float(w[0]), "w_10": float(w[9]), "w_31": float(w[30]), "w_32": float(w[31]),
            })

        # Align 5 12-step anomaly episodes on the exact post-prefix test timeline
        _, _, tm = _series((np.zeros(len(z_te), np.float32)[:1], np.zeros(len(z_te), np.float32)), W, len(x_te), "trailing")
        t_start = int(np.flatnonzero(tm)[0])
        y_te = np.zeros(len(x_te), dtype=np.int64)
        ep_mask = np.zeros(len(z_te), dtype=bool)
        for t0 in (600, 1200, 1800, 2400, 3000):
            y_te[t0 : t0 + 12] = 1
            ep_mask[t0 - t_start : t0 - t_start + 12] = True
        y_tl = y_te[tm]
        segs = _fast_segs(y_tl)

        scenarios = [
            ("S3a_TopEig_v1_3p5sig", float(3.5 * math.sqrt(lam1)) * v1, None),
            ("S3b_MidEig_v10_0p15", 0.15 * v10, None),
            ("S3c_NullEig_v31_0p08", 0.08 * v31, None),
            ("S3d_NullDrift_v31_0p04_plus_v10", 0.15 * v10, 0.04 * v31),
            ("S3e_NullDrift_v31_0p08_plus_v10", 0.15 * v10, 0.08 * v31),
        ]
        for sc_name, anom_vec, bg_vec in scenarios:
            z_mod = z_te.clone()
            if bg_vec is not None:
                z_mod = z_mod + bg_vec.unsqueeze(0)
            z_mod[ep_mask] = z_mod[ep_mask] + anom_vec.unsqueeze(0)
            for name, _ in prec_arms:
                te_s = mems[name].score_latents(z_mod)
                _, t_s, _ = _series((te_s[:1], te_s), W, len(x_te), "trailing")
                c_, h_, _ = cal[name]
                meta = {"scenario": sc_name, "seed": int(sd)}
                eval_curve_and_rules(meta, name, c_, h_, t_s, y_tl, segs, int(sd), rows, include_spot=True)
        del bundle; gc.collect()

    df = pd.DataFrame(rows)
    spot_pr = df[df["rule"] == "SPOT"][["scenario", "seed", "model", "pr_auc"]]
    cols = ["pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr"]
    by_rule = {
        r: df[df["rule"] == r].drop(columns=["pr_auc"], errors="ignore")
        .merge(spot_pr, on=["scenario", "seed", "model"], how="left")
        .groupby(["scenario", "model"], as_index=False)[[c for c in cols if c in df]].mean().to_dict("records")
        for r in ("cal0.005", "SPOT")
    }
    df_sp = pd.DataFrame(spec_rows)
    sp_cols = [c for c in df_sp.select_dtypes("number").columns if c != "seed"]
    return {
        "spectrum_and_weights": df_sp.groupby("model", as_index=False)[sp_cols].mean().to_dict("records"),
        "rules": by_rule,
    }


# --------------------------------------------------------------------------------------------
# Probe S4: Published NCAD (W=320) on Exact Synthetic Probes A1, A2, A3, B1 (+15s), B2
# --------------------------------------------------------------------------------------------
def _fit_ncad_model(tr_w: np.ndarray, val_mon_w: np.ndarray, k_ch: int, seed: int, device: torch.device) -> torch.nn.Module:
    """Exact training loop matching `scripts/tnnls_revision/run_r5_external_baselines.py:_train_eval_ncad`."""
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    cfg = CSMConfig(model_type="ncad", context_size=C, suspect_size=S, latent_dim=32)
    model = build_encoder(cfg, input_dim=int(k_ch), device=device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    inj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=int(seed))
    val_inj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=int(seed) + 1)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    for _ in range(1, 11):
        model.train()
        perm = np.random.permutation(len(tr_sub))
        for i in range(0, len(perm), bs):
            clean = tr_sub[perm[i : i + bs]]
            mod_w, lbl = inj.inject_batch(clean, C)
            ft = torch.from_numpy(mod_w).float().to(device)
            ct = torch.from_numpy(clean[:, :C]).float().to(device)
            lt = torch.from_numpy(lbl).float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = contrastive_loss(model(ft), model(ct), lt, margin=cfg.margin)
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        v_losses: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(val_mon_w), 128):
                clean = val_mon_w[i : i + 128]
                mod_w, lbl = val_inj.inject_batch(clean, C)
                ft = torch.from_numpy(mod_w).float().to(device)
                ct = torch.from_numpy(clean[:, :C]).float().to(device)
                lt = torch.from_numpy(lbl).float().to(device)
                v_losses.append(float(contrastive_loss(model(ft), model(ct), lt, margin=cfg.margin).item()))
        v_loss = float(np.mean(v_losses)) if v_losses else float("inf")
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 4:
                break
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model.eval()


@torch.inference_mode()
def _score_ncad(model: torch.nn.Module, windows: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for i in range(0, len(windows), batch_size):
        b = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
        d = torch.norm(model(b) - model(b[:, :C]), dim=-1)
        chunks.append(d.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float32)


def run_probe_s4_ncad_synth(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    a_rows, b1_rows, b2_rows = [], [], []
    ratio = lambda lst: float(sum(u for u, _ in lst) / sum(v for _, v in lst)) if sum(v for _, v in lst) else float("nan")  # noqa: E731
    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        sp = _split_nominal_5block_post(train, generate_nominal_telemetry(W + 64, seed=sd * 100 + 2))
        n_fit = (len(train) - int(len(train) * 0.35)) - max(416, int(len(train) * 0.22))
        sd_tr = train[:n_fit].astype(np.float64).std(0)
        pre_sc = np.where(sd_tr < 1e-8, 1.0, np.maximum(sd_tr, 0.01))

        model = _fit_ncad_model(sp["tr_w"], sp["val_mon_w"], K_CHANNELS, sd, device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        c_, h_, tau = _cal_split_trailing(_score_ncad(model, sp["post_w"][int(sp["offset_va"]) :], device), sp["len_va"])

        for sc_name, x_te, y_te in _synth_scenarios(sd, pre_sc):
            te_s = _score_ncad(model, _split_nominal_5block_post(train, x_te)["te_w"], device)
            _, t_s, tm = _series((te_s[:1], te_s), W, len(x_te), "trailing")
            y_tl, segs = y_te[tm], _fast_segs(y_te[tm])
            meta = {
                "scenario": sc_name, "seed": int(sd), "n_params": n_params, "tau_cal005": tau,
                "onset_er_cal005": float(np.mean([float(np.any(t_s[a : min(b, a + S)] > tau)) for a, b in segs])),
                "onset_recall_0_64_cal005": ratio([(int(np.sum(t_s[a : min(b, a + S)] > tau)), max(0, min(b, a + S) - a)) for a, b in segs]),
                "plateau_recall_64_800_cal005": ratio([(int(np.sum(t_s[a + S : b] > tau)), max(0, b - (a + S))) for a, b in segs]),
                "plateau_recall_320_800_cal005": ratio([(int(np.sum(t_s[a + W : b] > tau)), max(0, b - (a + W))) for a, b in segs]),
            }
            eval_curve_and_rules(meta, "NCAD", c_, h_, t_s, y_tl, segs, int(sd), a_rows, include_spot=True)

        # Probe B1 (+15 sigma offset parity) and Probe B2 (+5/+10 sigma step recovery)
        x_nom = generate_nominal_telemetry(3000, seed=sd * 100 + 66)
        sp_nom = _split_nominal_5block_post(train, x_nom)
        sp_sh = _split_nominal_5block_post(train, x_nom + (15.0 * pre_sc).astype(np.float32))
        te_pr = np.ascontiguousarray(sp_nom["te_w"][:256], dtype=np.float64)
        probe_pair = np.concatenate([te_pr, te_pr + 15.0], axis=0).astype(np.float32)
        prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            s_pr = _score_ncad(model, probe_pair, device)
            s_nom_w = _score_ncad(model, sp_nom["te_w"], device)
            s_sh_w = _score_ncad(model, sp_sh["te_w"], device)
            x_b = generate_nominal_telemetry(STEP_T0 + STEP_HORIZON + 64, seed=sd * 100 + 77)
            base_w = _score_ncad(model, _split_nominal_5block_post(train, x_b)["te_w"], device)
            step_w = {}
            for amp in (5.0, 10.0):
                x_st = x_b.copy(); x_st[STEP_T0:] += (amp * pre_sc).astype(np.float32)
                step_w[amp] = _score_ncad(model, _split_nominal_5block_post(train, x_st)["te_w"], device)
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev

        d_pr = np.abs(s_pr[:256] - s_pr[256:])
        _, s0, _ = _series((s_nom_w[:1], s_nom_w), W, len(x_nom), "trailing")
        _, s1, _ = _series((s_sh_w[:1], s_sh_w), W, len(x_nom), "trailing")
        f0, f1 = float(np.mean(s0 > tau)), float(np.mean(s1 > tau))
        b1_rows.append({
            "seed": int(sd), "model": "NCAD", "n_params": n_params, "tau_cal005": tau,
            "shift15_abs_err_noTF32": float(d_pr.max()),
            "shift15_rel_err_noTF32": float((d_pr / np.maximum(1.0, np.abs(s_pr[:256]))).max()),
            "fpr_nominal": f0, "fpr_post_shift15": f1, "delta_fpr_pp": 100.0 * (f1 - f0),
            "stream_max_abs_diff": float(np.max(np.abs(s0 - s1))),
        })
        _, base_s, tm_b = _series((base_w[:1], base_w), W, len(x_b), "trailing")
        i0 = STEP_T0 - int(np.flatnonzero(tm_b)[0])
        for amp, st_arr in step_w.items():
            _, st_s, _ = _series((st_arr[:1], st_arr), W, len(x_b), "trailing")
            s_post, s_ref = st_s[i0 : i0 + STEP_HORIZON], base_s[i0 : i0 + STEP_HORIZON]
            settle, sat = _settling_time(s_post, max(tau, 1e-9))
            b2_rows.append({
                "seed": int(sd), "model": "NCAD", "win_len": W, "step_sigma": float(amp), "tau_cal005": tau,
                "peak_score_to_cutoff": float(np.max(s_post) / max(tau, 1e-9)),
                "recovery_steps": int(settle), "never_recovers": int(sat),
                "fa_steps_total": int(np.sum(s_post > tau)), "fa_steps_in_64": int(np.sum(s_post[:S] > tau)),
                "fa_steps_64_to_320": int(np.sum(s_post[S:W] > tau)), "fa_steps_post_320": int(np.sum(s_post[W:] > tau)),
                "fa_rate_post_320": float(np.mean(s_post[W:] > tau)), "fa_rate_ref_post_320": float(np.mean(s_ref[W:] > tau)),
                "post_320_max_abs_diff_vs_ref": float(np.max(np.abs(s_post[W:] - s_ref[W:]))),
            })
        del model; gc.collect()

    df_a, df_b1, df_b2 = pd.DataFrame(a_rows), pd.DataFrame(b1_rows), pd.DataFrame(b2_rows)
    spot_pr = df_a[df_a["rule"] == "SPOT"][["scenario", "seed", "model", "pr_auc"]]
    a_cols = [
        "event_recall", "onset_er_cal005", "onset_recall_0_64_cal005",
        "plateau_recall_64_800_cal005", "plateau_recall_320_800_cal005",
        "f1", "pr_auc", "pauc_er_05", "pauc_er_01", "test_fpr", "hold_fpr", "n_params",
    ]
    probe_a = {
        r: df_a[df_a["rule"] == r].drop(columns=["pr_auc"], errors="ignore")
        .merge(spot_pr, on=["scenario", "seed", "model"], how="left")
        .groupby(["scenario", "model"], as_index=False)[[c for c in a_cols if c in df_a]].mean().to_dict("records")
        for r in ("cal0.005", "SPOT")
    }
    b1_num = [c for c in df_b1.select_dtypes("number").columns if c != "seed"]
    b2_num = [c for c in df_b2.select_dtypes("number").columns if c not in ("seed", "step_sigma", "win_len")]
    return {
        "probe_a": probe_a,
        "probe_b1_offset15": {"agg_mean": df_b1.groupby("model", as_index=False)[b1_num].mean().to_dict("records"), "per_seed": b1_rows},
        "probe_b2_step": {"agg_mean": df_b2.groupby(["model", "win_len", "step_sigma"], as_index=False)[b2_num].mean().to_dict("records"), "per_seed": b2_rows},
    }


def run_all_suite3_probes(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[SUITE3] Running Probe S1 (Amplitude Sweep)...", flush=True)
    s1 = run_probe_s1_amplitude(seeds, device)
    print(f"[SUITE3] Probe S1 done ({time.perf_counter() - t0:.1f}s). Running Probe S2 (Bimodal DSM)...", flush=True)
    s2 = run_probe_s2_bimodal_dsm(seeds, device)
    print(f"[SUITE3] Probe S2 done ({time.perf_counter() - t0:.1f}s). Running Probe S3 (Subspace v1/v10/v31)...", flush=True)
    s3 = run_probe_s3_subspace(seeds, device)
    print(f"[SUITE3] Probe S3 done ({time.perf_counter() - t0:.1f}s). Running Probe S4 (NCAD W=320)...", flush=True)
    s4 = run_probe_s4_ncad_synth(seeds, device)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[SUITE3] All 4 synthetic probes done ({elapsed:.1f}s).", flush=True)
    return {"meta": {"seeds": list(seeds), "k_channels": K_CHANNELS, "elapsed_s": elapsed}, "S1_amplitude_sweep": s1, "S2_bimodal_dsm": s2, "S3_subspace_precision": s3, "S4_ncad_synth": s4}
