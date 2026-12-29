"""Post-bug-fix Table VI SMAP+MSL 53-stream x 3-seed x 3-rule synchronization runner."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import src.models  # noqa: F401
from src.models import CellAutonomousNeuralBTSPModel, NeuralDeltaFWP, TwoPopNeuralBTSPModel
from src.models.online_adaptive_baselines import _delta_fwp_rollout_numba

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
SEEDS_3 = (42, 123, 456)


def _score_eval_3r(
    cal_raw: np.ndarray, hold_raw: np.ndarray, te_raw: np.ndarray,
    len_va: int, len_test: int, y_tl: np.ndarray,
    segs: list[tuple[int, int]], segs_e64: list[tuple[int, int]],
    pos: np.ndarray, nom: np.ndarray, div_by_tau: bool = False,
) -> dict[str, float]:
    cl = lambda a: np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=1e6, neginf=0.0)
    cal_pt, hold_pt, te_pt = _to_trailing_points(cl(cal_raw), cl(hold_raw), cl(te_raw), len_va, len_test)
    if div_by_tau:
        tau = max(float(_rate_threshold(cal_pt, 0.005)), 1e-6)
        cal_pt, hold_pt, te_pt = cal_pt / tau, hold_pt / tau, te_pt / tau
    th = float(_rate_threshold(cal_pt, 0.005))
    pred = (te_pt > th).astype(np.int8)
    pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
    pauc_e64 = exact_pauc_er(te_pt, y_tl, segs_e64, max_fprs=(0.05,))
    es = early_and_stratified_er(te_pt, y_tl, segs, th, early_windows=(64,))
    er, _ = _fast_event_stats(segs, pred)
    tp = int(np.sum((pred > 0) & pos))
    fp = int(np.sum((pred > 0) & nom))
    fn = int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    return {
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "early64_pauc_05_exact": float(pauc_e64["exact_pauc_05"]),
        "early64_pauc_05_grid10": float(es["early64_pauc_05"]),
        "early64_er_op": float(es["early64_er_op"]),
        "event_recall": float(er),
        "f1": float(2 * tp / denom) if denom > 0 else 0.0,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan"),
    }


def _eval_3rules_model(
    model_name: str, meta: dict[str, Any],
    d_cal: np.ndarray, d_hold: np.ndarray, d_te: np.ndarray, wh: dict[str, np.ndarray],
    len_va: int, len_test: int, y_tl: np.ndarray,
    segs: list[tuple[int, int]], segs_e64: list[tuple[int, int]],
    pos: np.ndarray, nom: np.ndarray, div_by_tau_joint: bool,
) -> list[dict[str, Any]]:
    mu_d = np.asarray(wh["mu_d"], dtype=np.float64)
    w_d = np.asarray(wh["w_d"], dtype=np.float64)
    uc, uh, ut = d_cal - mu_d[None, :], d_hold - mu_d[None, :], d_te - mu_d[None, :]
    specs = {
        "joint": (np.linalg.norm(uc @ w_d, axis=1).astype(np.float32), np.linalg.norm(uh @ w_d, axis=1).astype(np.float32), np.linalg.norm(ut @ w_d, axis=1).astype(np.float32), div_by_tau_joint),
        "raw_l2": (np.linalg.norm(uc, axis=1).astype(np.float32), np.linalg.norm(uh, axis=1).astype(np.float32), np.linalg.norm(ut, axis=1).astype(np.float32), False),
        "ch0_only": (np.abs(uc[:, 0]).astype(np.float32), np.abs(uh[:, 0]).astype(np.float32), np.abs(ut[:, 0]).astype(np.float32), False),
    }
    return [
        {**meta, "model": model_name, "scoring_rule": rule,
         **_score_eval_3r(sc_c, sc_h, sc_t, len_va, len_test, y_tl, segs, segs_e64, pos, nom, div_by_tau=dbt)}
        for rule, (sc_c, sc_h, sc_t, dbt) in specs.items()
    ]


def cmd_table6(seeds: tuple[int, ...] = SEEDS_3) -> None:
    """Rerun all 53 SMAP+MSL streams x 3 seeds across joint, raw_l2, and ch0_only."""
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = pd.read_csv(REP / "smap_msl_class_manifest.csv").sort_values(["dataset", "stream"]).reset_index(drop=True)
    out_csv = REP / "btsp_postfix_table6_smap_msl_3rules.csv"
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["model"])) for r in rows if r["scoring_rule"] == "joint"}
    t0 = time.perf_counter()

    for idx, rec in enumerate(manifest.to_dict("records"), start=1):
        ds, ch, st, cls = str(rec["dataset"]), str(rec["chan_id"]), str(rec["stream"]), str(rec["post_warmup_class"])
        needed_seeds = [
            sd for sd in seeds
            if any((st, sd, m) not in done for m in ("NeuralBTSP_Standalone", "NeuralBTSP_NoPlast_Standalone", "CA_NeuralBTSP_V2", "NeuralDeltaFWP"))
        ]
        if not needed_seeds:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w, k_ch = va_w[:n_cal_w], va_w[n_cal_w:], int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        segs_e64 = [(a, min(b, a + 64)) for a, b in segs]
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)
        blks_x = {k: b[:, -1, :].astype(np.float32, copy=False) for k, b in (("cal", cal_w), ("hold", hold_w), ("te", te_w))}

        for sd in needed_seeds:
            meta = {"dataset": ds, "stream": st, "post_warmup_class": cls, "k_channels": k_ch, "seed": sd}

            torch.manual_seed(sd); np.random.seed(sd)
            m_nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(dev_gpu)
            m_nb.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p1_epochs=30, p2_epochs=45, seed=sd)
            nb_enc = {k: m_nb._encode_ca3_batched(blks_x[k]) for k in ("cal", "hold", "te")}
            nb_pl = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=True)[0] for k in ("cal", "hold", "te")}
            nb_np = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=False)[0] for k in ("cal", "hold", "te")}
            assert m_nb._whiten_pl is not None and m_nb._whiten_nopl is not None

            if (st, sd, "NeuralBTSP_Standalone") not in done:
                rows.extend(_eval_3rules_model("NeuralBTSP_Standalone", meta, nb_pl["cal"], nb_pl["hold"], nb_pl["te"], m_nb._whiten_pl, len_va, len_test, y_tl, segs, segs_e64, pos, nom, True))
                done.add((st, sd, "NeuralBTSP_Standalone"))
            if (st, sd, "NeuralBTSP_NoPlast_Standalone") not in done:
                rows.extend(_eval_3rules_model("NeuralBTSP_NoPlast_Standalone", meta, nb_np["cal"], nb_np["hold"], nb_np["te"], m_nb._whiten_nopl, len_va, len_test, y_tl, segs, segs_e64, pos, nom, True))
                done.add((st, sd, "NeuralBTSP_NoPlast_Standalone"))

            if (st, sd, "CA_NeuralBTSP_V2") not in done:
                torch.manual_seed(sd); np.random.seed(sd)
                m_ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(dev_gpu)
                m_ca.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=sd, phase1_source=m_nb)
                ca_pl = {k: m_ca._rollout_np(*nb_enc[k], enable_plasticity=True)[0] for k in ("cal", "hold", "te")}
                assert m_ca._whiten_pl is not None
                rows.extend(_eval_3rules_model("CA_NeuralBTSP_V2", meta, ca_pl["cal"], ca_pl["hold"], ca_pl["te"], m_ca._whiten_pl, len_va, len_test, y_tl, segs, segs_e64, pos, nom, False))
                done.add((st, sd, "CA_NeuralBTSP_V2"))
                del m_ca

            if (st, sd, "NeuralDeltaFWP") not in done:
                torch.manual_seed(sd); np.random.seed(sd)
                m_dr = NeuralDeltaFWP(input_dim=k_ch).to(dev_gpu)
                m_dr.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=sd, phase1_source=m_nb)
                eta_v, rho_v = m_dr._eta_rho_float()
                dr_res = {k: _delta_fwp_rollout_numba(*nb_enc[k], eta_v, rho_v)[0] for k in ("cal", "hold", "te")}
                assert m_dr._whiten is not None
                rows.extend(_eval_3rules_model("NeuralDeltaFWP", meta, dr_res["cal"], dr_res["hold"], dr_res["te"], m_dr._whiten, len_va, len_test, y_tl, segs, segs_e64, pos, nom, False))
                done.add((st, sd, "NeuralDeltaFWP"))
                del m_dr

            del m_nb

        if idx % 5 == 0 or idx == len(manifest):
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[T6-SMAP {idx:2d}/{len(manifest)}] {st:14s} ({cls:10s}) rows={len(rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    atomic_write_csv(pd.DataFrame(rows), out_csv)
    print(f"[T6-SMAP DONE] saved {out_csv} rows={len(rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
