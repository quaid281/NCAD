"""Post-bug-fix Pooled-35 Table IV (ablations, H_sig hierarchy) & Table V(c) (adapt_z) runner.

Supports deterministic stream-level sharding (--skip-first, --shard-id, --num-shards)
and clean merging into the canonical reports/btsp_postfix_table{4_ablations,4_hsig,5c_adapt_z}.csv.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import src.models  # noqa: F401
from src.models import (
    AblationNeuralBTSPModel,
    CellAutonomousNeuralBTSPModel,
    LinearLOONeuralBTSPModel,
    SinglePopPlasticBTSP,
    TwoPopNeuralBTSPModel,
)
from src.models.btsp_audit_controls import alarm_episode_stats
from src.models.neural_btsp import _build_whitener_from_residuals
from src.models.neural_btsp_ablations import (
    _p1_parameters,
    fit_phase1_backbone,
    run_phase2_and_whiteners,
)

from scripts.run_btsp_adaptive_thresholds import RULES as ADAPT_RULES, causal_streaming_thresholds
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_neural_btsp_component_ablation import _score_variant_points
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_tnnls_r2_ca_isolation import (
    ARM_CONFIGS,
    SIGMOID_ETA_INIT_008,
    ArmConfig,
    _build_p2_episodes_np,
    _eval_scores_full,
    _fit_arm_phase2,
    _IsoBPTTFn,
    _latency_budget_rates,
    _point_f1,
    _rollout_blocks,
    _warmup_kernels,
)
from scripts.run_tnnls_reviewer_controls import (
    _eval_arm_row,
    _neural_param_count,
    _score_model_blocks,
    _sync_cuda,
)
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
SEEDS_3 = (42, 123, 456)
ARM_BY_NAME = {c.name: c for c in ARM_CONFIGS}

V1SIG_REVISED_P2 = ArmConfig(
    "V1Sig_RevisedP2Only", "Arm F_sig", False, False, False, True,
    0.4, 0.0, 0.0, -1.2, -0.5, -4.5, 1, 192, True, 3e-2, 0.01, 12,
)
HSIG_CFG = V1SIG_REVISED_P2._replace(name="V1_PerChanComp_RevisedP2_SigEta", label="Arm H_sig", per_ch_comp=True)
S4_SIG_ARMS: tuple[ArmConfig, ...] = (
    ArmConfig("V1Sig_PerChanEtaOnly", "S4_Eta", False, False, True, True, 2.4, 2.6, 1.6, SIGMOID_ETA_INIT_008, -0.3, -4.5, 4, 128, False, 2e-2, 0.05, 8),
    ArmConfig("V1Sig_PerChanThetaOnly", "S4_Theta", False, True, False, True, 2.4, 2.6, 1.6, SIGMOID_ETA_INIT_008, -0.5, -4.5, 4, 128, False, 2e-2, 0.05, 8),
    ArmConfig("V1Sig_PerChanCompOnly", "S4_Comp", True, False, False, True, 2.4, 2.6, 1.6, SIGMOID_ETA_INIT_008, -0.3, -4.5, 4, 128, False, 2e-2, 0.05, 8),
)


def _pooled35_streams() -> list[tuple[str, str, str]]:
    return [("act11", d, c) for d, c in ACT11_STREAMS] + [("rem24", d, c) for d, c in REM24_STREAMS]


def _fit_arm_p2_split_lr(
    cfg: ArmConfig, p1_cpu: TwoPopNeuralBTSPModel, k_ch: int, d_ca3: int, sig_nom_np: np.ndarray,
    x_sel: np.ndarray, x_q: np.ndarray, enc_full: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    p1_val_mse: float, p2_dev: torch.device, seed: int, eta_lr: float = 0.1, p2_epochs: int = 45,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Train stride-4 sigmoid single-change arm with separate lr on raw_eta (matching NeuralBTSP)."""
    torch.manual_seed(seed); np.random.seed(seed)
    t_s = time.perf_counter()
    logit_lam_d = torch.nn.Parameter(torch.full((k_ch,), cfg.init_logit_d, device=p2_dev))
    logit_lam_p = torch.nn.Parameter(torch.tensor(cfg.init_logit_p, device=p2_dev))
    logit_lam_e = torch.nn.Parameter(torch.full((d_ca3,), cfg.init_logit_e, device=p2_dev))
    raw_eta = torch.nn.Parameter(torch.full((k_ch,), cfg.init_raw_eta, device=p2_dev) if cfg.per_ch_eta else torch.tensor(cfg.init_raw_eta, device=p2_dev))
    raw_theta = torch.nn.Parameter(torch.full((k_ch,), cfg.init_raw_theta, device=p2_dev) if cfg.per_ch_theta else torch.tensor(cfg.init_raw_theta, device=p2_dev))
    raw_rho = torch.nn.Parameter(torch.tensor(cfg.init_raw_rho, device=p2_dev))
    sig_nom_t = torch.from_numpy(sig_nom_np.astype(np.float32)).to(p2_dev)
    sig_nom_f64 = np.ascontiguousarray(sig_nom_np, dtype=np.float64)

    y_np, yb_np, ph_np, n_eps, l_ep = _build_p2_episodes_np(cfg, p1_cpu, x_sel, x_q, enc_full, p2_dev)
    p2_other = [logit_lam_d, logit_lam_p, logit_lam_e, raw_theta, raw_rho]
    p2_params = p2_other + [raw_eta]
    p2_meta_mse, grad_steps = float(p1_val_mse), 0
    if y_np is not None and yb_np is not None and ph_np is not None and p2_epochs > 0:
        opt2 = torch.optim.AdamW([{"params": p2_other, "lr": cfg.lr}, {"params": [raw_eta], "lr": eta_lr}], weight_decay=1e-2)
        warm = min(cfg.warm_max, y_np.shape[1] // 4)
        mse_st = float(np.mean((y_np[:, warm:] - yb_np[:, warm:]) ** 2)) + 1e-4
        for _ in range(p2_epochs):
            opt2.zero_grad(set_to_none=True)
            eta_raw = 0.95 * torch.sigmoid(raw_eta)
            eta_vec = eta_raw if cfg.per_ch_eta else eta_raw.expand(k_ch)
            th_vec = (F.softplus(raw_theta) * sig_nom_t) if cfg.per_ch_theta else F.softplus(raw_theta).expand(k_ch)
            mse_pl = _IsoBPTTFn.apply(
                torch.sigmoid(logit_lam_d), torch.sigmoid(logit_lam_p), torch.sigmoid(logit_lam_e),
                eta_vec, th_vec, 0.02 * torch.sigmoid(raw_rho),
                y_np, yb_np, ph_np, sig_nom_f64, float(p1_cpu.w_max), cfg.per_ch_comp, cfg.per_ch_theta, False, warm,
            )
            loss2 = (mse_pl / mse_st) + cfg.eta_l1 * (torch.mean(eta_raw) if cfg.per_ch_eta else eta_raw)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
            opt2.step()
            grad_steps += 1
        p2_meta_mse = float(mse_pl.detach().item())

    p2_sec = time.perf_counter() - t_s
    with torch.no_grad():
        eta_t = 0.95 * torch.sigmoid(raw_eta)
        eta_np = (eta_t if cfg.per_ch_eta else eta_t.expand(k_ch)).cpu().numpy().astype(np.float64)
        alpha_th_np = (F.softplus(raw_theta) if cfg.per_ch_theta else F.softplus(raw_theta).expand(k_ch)).cpu().numpy().astype(np.float64)
        th_np = alpha_th_np * sig_nom_f64 if cfg.per_ch_theta else alpha_th_np
        params = {
            "lam_d": torch.sigmoid(logit_lam_d).cpu().numpy().astype(np.float64),
            "lam_p": float(torch.sigmoid(logit_lam_p).item()),
            "lam_e": torch.sigmoid(logit_lam_e).cpu().numpy().astype(np.float64),
            "eta": eta_np, "theta": th_np, "alpha_theta": alpha_th_np, "sig_nom": sig_nom_f64,
            "rho": float(0.02 * torch.sigmoid(raw_rho).item()), "w_max": float(p1_cpu.w_max),
        }
    tel = {
        "learned_eta": float(np.mean(eta_np)), "min_eta": float(np.min(eta_np)), "max_eta": float(np.max(eta_np)),
        "pct_eta_zero": 100.0 if float(np.max(eta_np)) <= 1e-12 else 0.0,
        "frac_ch_eta_zero": float(np.mean(eta_np <= 1e-12)), "learned_theta": float(np.mean(th_np)),
        "p1_val_mse": float(p1_val_mse), "p2_meta_mse": p2_meta_mse, "p2_grad_steps": float(grad_steps),
        "p2_n_episodes": float(n_eps), "p2_ep_len": float(l_ep), "p2_total_ep_steps": float(grad_steps * n_eps * l_ep),
        "p2_sec": float(p2_sec), "p2_param_cnt": float(sum(p.numel() for p in p2_params)),
    }
    return params, tel


def _eval_adapt_z_rows(
    model_name: str, cal_pt: np.ndarray, hold_pt: np.ndarray, te_pt: np.ndarray,
    y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, meta: dict[str, Any],
) -> list[dict[str, Any]]:
    cal_c = np.nan_to_num(cal_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    hold_c = np.nan_to_num(hold_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    te_c = np.nan_to_num(te_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    pauc_raw = exact_pauc_er(te_c.astype(np.float32), y_tl, segs, max_fprs=(0.05, 0.01))
    th_fixed = float(_rate_threshold(cal_c, 0.005))
    rows: list[dict[str, Any]] = []
    for rule in ADAPT_RULES:
        if rule == "Fixed_p995":
            thr_h, thr_t = np.full(len(hold_c), th_fixed, np.float64), np.full(len(te_c), th_fixed, np.float64)
        else:
            gated = rule == "Adaptive_Gated"
            thr_h, _ = causal_streaming_thresholds(cal_c, hold_c, gated=gated)
            thr_t, _ = causal_streaming_thresholds(cal_c, te_c, gated=gated)
        z_te = te_c / np.maximum(thr_t, 1e-6)
        pauc_z = exact_pauc_er(z_te.astype(np.float64), y_tl, segs, max_fprs=(0.05, 0.01))
        pred = (te_c > thr_t).astype(np.int8)
        er, mean_delay = _fast_event_stats(segs, pred)
        lat = _latency_budget_rates(segs, pred)
        ep_st = alarm_episode_stats(pred, y_tl)
        rows.append({
            **meta, "model": model_name, "rule": rule,
            "exact_pauc_05_raw": float(pauc_raw["exact_pauc_05"]), "exact_pauc_01_raw": float(pauc_raw["exact_pauc_01"]),
            "exact_pauc_05_z": float(pauc_z["exact_pauc_05"]), "exact_pauc_01_z": float(pauc_z["exact_pauc_01"]),
            "event_recall": float(er), "f1": _point_f1(pred, pos, nom),
            "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
            "hold_fpr": float(np.mean(hold_c > thr_h)) if len(hold_c) else float("nan"),
            "det_le64": lat["det_le64"], "mean_delay": float(mean_delay) if np.isfinite(mean_delay) else float("nan"),
            **ep_st,
        })
    return rows


def cmd_table4_and_5c(
    seeds: tuple[int, ...] = SEEDS_3,
    skip_first: int = 0,
    shard_id: int = 0,
    num_shards: int = 1,
    shard_tag: str = "",
) -> None:
    """Rerun all affected Table IV ablations, reconciled H_sig hierarchy, and Table V(c) adapt_z."""
    torch.set_num_threads(4)
    numba.set_num_threads(min(4, int(numba.config.NUMBA_NUM_THREADS)))
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_cpu = torch.device("cpu")
    _warmup_kernels()

    pfx = f"btsp_postfix_t4_{shard_tag}_" if shard_tag else "btsp_postfix_table4_"
    out_abl = REP / f"{pfx}ablations.csv"
    out_hsig = REP / f"{pfx}hsig.csv"
    out_5c = REP / (f"btsp_postfix_t4_{shard_tag}_adapt_z.csv" if shard_tag else "btsp_postfix_table5c_adapt_z.csv")

    all_streams = _pooled35_streams()
    selected = [
        (idx0, cohort, ds, ch)
        for idx0, (cohort, ds, ch) in enumerate(all_streams)
        if idx0 >= skip_first and (idx0 - skip_first) % num_shards == shard_id
    ]
    rows_abl: list[dict[str, Any]] = []
    rows_hsig: list[dict[str, Any]] = []
    rows_5c: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for pos_i, (idx0, cohort, ds, ch) in enumerate(selected, start=1):
        s_key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        eval_blks = {"cal": cal_w, "hold": hold_w, "te": te_w}
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)
        x_sel = sel_w[:, -1, :].astype(np.float32, copy=False)
        x_q = q_w[:, -1, :].astype(np.float32, copy=False)

        for sd in seeds:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}

            torch.manual_seed(sd); np.random.seed(sd)
            _sync_cuda(p1_dev); t_p1 = time.perf_counter()
            p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_master, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev); p1_sec = time.perf_counter() - t_p1
            p1_param_cnt = int(sum(p.numel() for p in _p1_parameters(p1_master)))
            p1_master.telemetry_ = {"p1_val_mse": float(p1_val_mse)}

            for arm_name, variant, skip_p2 in (
                ("NeuralBTSP", "Full", False), ("NoPlast", "NoPlasticity", True),
                ("NoPlateauGate", "NoPlateauGate", False), ("NoCompetition", "PlasticOnly", False),
                ("FixedBiophys", "FixedBiophys", True),
            ):
                torch.manual_seed(sd); np.random.seed(sd); t2 = time.perf_counter()
                m = AblationNeuralBTSPModel(input_dim=k_ch, variant=variant)
                m.load_state_dict({k: v.to(p1_dev) for k, v in p1_state.items()})
                m.x_mu_, m.x_sd_ = x_mu.copy(), x_sd.copy()
                for p in _p1_parameters(m):
                    p.requires_grad_(False)
                tel = run_phase2_and_whiteners(m, sel_w, q_w, p1_dev, p2_epochs=45, p1_val_mse=p1_val_mse, skip_phase2=skip_p2)
                fit_sec = p1_sec + (time.perf_counter() - t2)
                cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(m, eval_blks, len_va, len_test, p1_dev)
                rows_abl.append(_eval_arm_row(arm_name, cp, hp, tp, meta, y_tl, segs, pos, nom,
                                              {**tel, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec, "n_params": float(_neural_param_count(m))}))
                if arm_name == "NeuralBTSP":
                    rows_5c.extend(_eval_adapt_z_rows("NeuralBTSP_V1", cp, hp, tp, y_tl, segs, pos, nom, meta))
                elif arm_name == "NoPlast":
                    rows_5c.extend(_eval_adapt_z_rows("Frozen_NeuralBTSP", cp, hp, tp, y_tl, segs, pos, nom, meta))
                del m

            torch.manual_seed(sd); np.random.seed(sd); t2 = time.perf_counter()
            m_tsp = SinglePopPlasticBTSP(input_dim=k_ch)
            tel_tsp = m_tsp.fit_two_phase(tr_w, sel_w, q_w, p1_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
            fit_sec = p1_sec + (time.perf_counter() - t2)
            cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(m_tsp, eval_blks, len_va, len_test, p1_dev)
            rows_abl.append(_eval_arm_row("TrueSinglePop", cp, hp, tp, meta, y_tl, segs, pos, nom,
                                          {**tel_tsp, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec, "n_params": float(_neural_param_count(m_tsp))}))
            del m_tsp

            torch.manual_seed(sd); np.random.seed(sd); tf = time.perf_counter()
            lin_m = LinearLOONeuralBTSPModel(input_dim=k_ch)
            p1_lin, x_mu_l, x_sd_l, p1_val_l = fit_phase1_backbone(lin_m, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            lin_m.load_state_dict({k: v.to(p1_dev) for k, v in p1_lin.items()})
            lin_m.x_mu_, lin_m.x_sd_ = x_mu_l.copy(), x_sd_l.copy()
            tel_l = run_phase2_and_whiteners(lin_m, sel_w, q_w, p1_dev, p2_epochs=45, p1_val_mse=p1_val_l)
            fit_sec = time.perf_counter() - tf
            cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(lin_m, eval_blks, len_va, len_test, p1_dev)
            rows_abl.append(_eval_arm_row("LinearLOO", cp, hp, tp, meta, y_tl, segs, pos, nom,
                                          {**tel_l, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec, "n_params": float(_neural_param_count(lin_m))}))
            del lin_m

            torch.manual_seed(sd); np.random.seed(sd); tf = time.perf_counter()
            v1_self = TwoPopNeuralBTSPModel(input_dim=k_ch, allow_self=True)
            v1_self.fit_two_phase(tr_w, sel_w, q_w, p1_dev, p1_epochs=30, p2_epochs=45, seed=sd)
            fit_v1s = time.perf_counter() - tf
            cp, hp, tp, inf, sc_sec = _score_variant_points(v1_self, eval_blks, len_va, len_test)
            rows_abl.append(_eval_arm_row("NeuralBTSP_AllowSelf", cp, hp, tp, meta, y_tl, segs, pos, nom,
                                          {**v1_self.telemetry_, **inf, "fit_sec": fit_v1s, "score_sec": sc_sec, "te_score_sec": float("nan"),
                                           "n_params": float(sum(p.numel() for p in v1_self.parameters()))}))
            torch.manual_seed(sd); np.random.seed(sd); tf = time.perf_counter()
            ca_self = CellAutonomousNeuralBTSPModel(input_dim=k_ch, allow_self=True)
            ca_self.fit_two_phase(tr_w, sel_w, q_w, p1_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=v1_self)
            fit_cas = time.perf_counter() - tf
            cp, hp, tp, inf, sc_sec = _score_variant_points(ca_self, eval_blks, len_va, len_test)
            rows_abl.append(_eval_arm_row("CA_AllowSelf", cp, hp, tp, meta, y_tl, segs, pos, nom,
                                          {**ca_self.telemetry_, **inf, "fit_sec": fit_cas, "score_sec": sc_sec, "te_score_sec": float("nan"),
                                           "n_params": float(ca_self.param_count())}))
            del v1_self, ca_self

            enc_full = {bk: p1_master._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                        for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))}
            ys, ybs, _ = enc_full["sel"]
            warm_s = min(16, max(0, len(ys) // 4))
            sig_nom_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
            p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_cpu)
            p1_cpu.load_state_dict({k: v.to(p2_cpu) for k, v in p1_state.items()})
            p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
            for p in p1_cpu.parameters():
                p.requires_grad_(False)
            p1_cpu.eval()

            for cfg_arm, use_split_lr in ((V1SIG_REVISED_P2, False), (HSIG_CFG, False), (ARM_BY_NAME["CA_Full"], False), *((c, True) for c in S4_SIG_ARMS)):
                params, tel = (_fit_arm_p2_split_lr(cfg_arm, p1_cpu, k_ch, p1_master.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_cpu, sd)
                               if use_split_lr else _fit_arm_phase2(cfg_arm, p1_cpu, k_ch, p1_master.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_cpu, sd))
                ro, max_w, mean_g, sc_sec, te_sc_sec = _rollout_blocks(cfg_arm, params, enc_full)
                wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
                c_raw, h_raw, t_raw = _whiten_norm(ro["cal"]["d_eff"], wh), _whiten_norm(ro["hold"]["d_eff"], wh), _whiten_norm(ro["te"]["d_eff"], wh)
                ev = _eval_scores_full(c_raw, h_raw, t_raw, len_va, len_test, y_tl, segs, pos, nom)
                rows_hsig.append({**meta, "arm": cfg_arm.name, **ev, **tel, "max_abs_w": max_w, "mean_plat_gate": mean_g,
                                  "fit_sec": p1_sec + tel["p2_sec"], "score_sec": sc_sec, "te_score_sec": te_sc_sec,
                                  "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"]))})
                if cfg_arm.name == "CA_Full":
                    ca_pts = _to_trailing_points(c_raw, h_raw, t_raw, len_va, len_test)
                    rows_5c.extend(_eval_adapt_z_rows("CA_NeuralBTSP_V2", *ca_pts, y_tl, segs, pos, nom, meta))
                    ha_d = {bk: np.where(ro[bk]["d_pl"] ** 2 <= ro[bk]["d_st"] ** 2, ro[bk]["d_pl"], ro[bk]["d_st"]) for bk in ("sel", "q", "cal", "hold", "te")}
                    wh_ha = _build_whitener_from_residuals([ha_d["sel"], ha_d["q"]])
                    ev_ha = _eval_scores_full(_whiten_norm(ha_d["cal"], wh_ha), _whiten_norm(ha_d["hold"], wh_ha), _whiten_norm(ha_d["te"], wh_ha), len_va, len_test, y_tl, segs, pos, nom)
                    rows_hsig.append({**meta, "arm": "CA_HardArgmin", **ev_ha, **tel, "max_abs_w": max_w, "mean_plat_gate": mean_g,
                                      "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"]))})
            del p1_master, p1_cpu

        atomic_write_csv(pd.DataFrame(rows_abl), out_abl)
        atomic_write_csv(pd.DataFrame(rows_hsig), out_hsig)
        atomic_write_csv(pd.DataFrame(rows_5c), out_5c)
        print(f"[T4/{shard_tag or 'all'} {pos_i:2d}/{len(selected)}] #{idx0:02d} {s_key:26s} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"[T4/{shard_tag or 'all'} DONE] abl={len(rows_abl)} hsig={len(rows_hsig)} t5c={len(rows_5c)} ({time.perf_counter()-t0:.1f}s)", flush=True)


def merge_table4_shards(tags: list[str]) -> None:
    """Merge Table IV & V(c) shard CSVs into final canonical files and verify completeness."""
    for kind, out_name, dedup_cols, expected_rows in (
        ("ablations", "btsp_postfix_table4_ablations.csv", ["stream", "seed", "arm"], 35 * 3 * 9),
        ("hsig", "btsp_postfix_table4_hsig.csv", ["stream", "seed", "arm"], 35 * 3 * 7),
        ("adapt_z", "btsp_postfix_table5c_adapt_z.csv", ["stream", "seed", "model", "rule"], 35 * 3 * 3 * 3),
    ):
        frames = [pd.read_csv(REP / f"btsp_postfix_t4_{tg}_{kind}.csv") for tg in tags]
        df = pd.concat(frames, ignore_index=True).drop_duplicates(dedup_cols, keep="last")
        assert len(df) == expected_rows, f"{out_name}: got {len(df)} rows, expected {expected_rows}"
        assert df["stream"].nunique() == 35, f"{out_name}: got {df['stream'].nunique()} streams"
        atomic_write_csv(df, REP / out_name)
        print(f"[MERGE OK] {out_name}: {len(df)} rows, 35 streams", flush=True)
