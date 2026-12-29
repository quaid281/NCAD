"""Post-bug-fix switching companion runs and Table III(c) circular-shift / HAI max|W| runner."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import src.models  # noqa: F401
from src.models import (
    BoundedDeltaFWP,
    CellAutonomousNeuralBTSPModel,
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    TwoPopNeuralBTSPModel,
)
from src.models.btsp_audit_controls import CASinglePopPlasticBTSP
from src.models.ca_clipped_delta import (
    fit_ca_clipped_delta_phase2,
    rollout_ca_clipped_delta_blocks,
    warmup_clipped_delta_kernels,
)
from src.models.neural_btsp import _build_whitener_from_residuals

from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR,
    FROZEN_CFG_PATH as HAI_CFG_PATH,
    _to_trailing_1d,
    build_hai_5block_split,
)
from scripts.run_btsp_r4_null_dispersion import (
    _summarize_cohort_reps,
    circ_shift_replicates,
    fast_exact_pauc_er,
)
from scripts.run_btsp_r5_audit_fixes import _fit_and_eval_bounded_delta_variants
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_tnnls_r2_scale_and_regime import (
    _build_multiregime_episodes,
    _eval_regime_sequence,
    _pack_trajectories,
)
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
SEEDS_3 = (42, 123, 456)


def _pooled35_streams() -> list[tuple[str, str, str]]:
    return [("act11", d, c) for d, c in ACT11_STREAMS] + [("rem24", d, c) for d, c in REM24_STREAMS]


def cmd_switching(n_seeds: int = 10) -> None:
    """Run 10-seed CUDA pre-__init__-seeded companion switching models + anchor parity."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_cpu = torch.device("cpu")
    warmup_clipped_delta_kernels()
    t3_sw = json.loads((REP / "btsp_t3_switching_seeded.json").read_text(encoding="utf-8"))

    comp_models = (
        "CA_NeuralBTSP", "Hsig_Clip", "CA_SinglePop",
        "BoundedDeltaFWP", "BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh",
    )
    aba_ph = [("regime_b", 800, 2000), ("return_a", 2000, 3000)]
    ext_ph = [("regime_b1", 800, 1800), ("regime_c1", 1800, 2800), ("return_a", 2800, 3800), ("return_b", 3800, 4800)]
    rows_aba: list[dict[str, Any]] = []
    rows_ext: list[dict[str, Any]] = []
    tr_ext: dict[str, list[np.ndarray]] = {m: [] for m in comp_models}
    t0 = time.perf_counter()

    for sd in range(n_seeds):
        ep = _build_multiregime_episodes(sd)
        tr, sel, q, cal, te_aba, te_ext = ep["tr"], ep["sel"], ep["q"], ep["cal"], ep["aba"], ep["abcab"]
        m_seed = 42 + sd

        torch.manual_seed(m_seed)
        np.random.seed(m_seed)
        m_v1 = TwoPopNeuralBTSPModel(input_dim=8).to(device)
        m_v1.fit_two_phase(tr, sel, q, device, p1_epochs=30, p2_epochs=45, seed=m_seed)

        torch.manual_seed(m_seed)
        np.random.seed(m_seed)
        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=8).to(device)
        m_v2.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=m_seed, phase1_source=m_v1)
        ca_sc = (m_v2.score_block(cal, True)[0], m_v2.score_block(te_aba, True)[0], m_v2.score_block(te_ext, True)[0])

        empty_blk = (np.zeros((0, 8), np.float64), np.zeros((0, 8), np.float64), np.zeros((0, 8, m_v1.d_ca3), np.float64))
        enc_a = {bk: m_v1._encode_ca3_batched(bw[:, -1, :].astype(np.float32)) for bk, bw in (("sel", sel), ("q", q), ("cal", cal), ("te", te_aba))}
        enc_a["hold"] = empty_blk
        ys, ybs, _ = enc_a["sel"]
        sig_np = np.sqrt(np.mean((ys[min(16, len(ys) // 4) :] - ybs[min(16, len(ybs) // 4) :]) ** 2, axis=0) + 1e-4).astype(np.float32)
        hc_params, _ = fit_ca_clipped_delta_phase2(
            m_v1, 8, m_v1.d_ca3, sig_np, enc_a, float(m_v1.telemetry_["p1_val_mse"]), p2_cpu, m_seed,
            drive_scale=float(m_v1.w_max), per_ch_eta=False, per_ch_theta=False,
        )
        ro_a = rollout_ca_clipped_delta_blocks(hc_params, enc_a)[0]
        ro_e = rollout_ca_clipped_delta_blocks(hc_params, {**enc_a, "te": m_v1._encode_ca3_batched(te_ext[:, -1, :].astype(np.float32))})[0]
        wh_hc = _build_whitener_from_residuals([ro_a["sel"]["d_eff"], ro_a["q"]["d_eff"]])
        hc_sc = (_whiten_norm(ro_a["cal"]["d_eff"], wh_hc), _whiten_norm(ro_a["te"]["d_eff"], wh_hc), _whiten_norm(ro_e["te"]["d_eff"], wh_hc))

        torch.manual_seed(m_seed)
        np.random.seed(m_seed)
        m_sp = CASinglePopPlasticBTSP(input_dim=8).to(device)
        m_sp.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=m_seed, phase1_source=m_v1)
        sp_sc = (m_sp.score_block(cal, True)[0], m_sp.score_block(te_aba, True)[0], m_sp.score_block(te_ext, True)[0])

        torch.manual_seed(m_seed)
        np.random.seed(m_seed)
        m_bd = BoundedDeltaFWP(input_dim=8).to(device)
        m_bd.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=m_seed, phase1_source=m_v1)
        bd_res = _fit_and_eval_bounded_delta_variants(
            m_bd, sel[:, -1, :], q[:, -1, :],
            {"cal": cal[:, -1, :], "aba": te_aba[:, -1, :], "ext": te_ext[:, -1, :]},
        )

        scorers = {
            "CA_NeuralBTSP": ca_sc, "Hsig_Clip": hc_sc, "CA_SinglePop": sp_sc,
            "BoundedDeltaFWP": (bd_res["BoundedDeltaFWP"][0]["cal"], bd_res["BoundedDeltaFWP"][0]["aba"], bd_res["BoundedDeltaFWP"][0]["ext"]),
            "BoundedDeltaFWP_CompGlobal": (bd_res["BoundedDeltaFWP_CompGlobal"][0]["cal"], bd_res["BoundedDeltaFWP_CompGlobal"][0]["aba"], bd_res["BoundedDeltaFWP_CompGlobal"][0]["ext"]),
            "BoundedDeltaFWP_CompPerCh": (bd_res["BoundedDeltaFWP_CompPerCh"][0]["cal"], bd_res["BoundedDeltaFWP_CompPerCh"][0]["aba"], bd_res["BoundedDeltaFWP_CompPerCh"][0]["ext"]),
        }
        for name, (cs, a_s, e_s) in scorers.items():
            tau = float(_rate_threshold(cs, 0.005))
            rows_aba.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(a_s, tau, aba_ph, 3000)})
            rows_ext.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(e_s, tau, ext_ph, 4800)})
            tr_ext[name].append(e_s.astype(np.float64) / max(tau, 1e-6))

        del m_v1, m_v2, m_sp, m_bd
        print(f"[POSTFIX-SWITCH seed {sd+1:2d}/{n_seeds}] ({time.perf_counter()-t0:.1f}s)", flush=True)

    def _agg(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        df = pd.DataFrame(rows)
        cols = [c for c in df.columns if c not in ("seed", "model")]
        return [
            {
                "model": m, "n_seeds": int((df["model"] == m).sum()),
                **{f"{c}_mean": float(df.loc[df["model"] == m, c].mean()) for c in cols},
                **{f"{c}_std": float(df.loc[df["model"] == m, c].std(ddof=1)) for c in cols},
                **{f"{c}_median": float(df.loc[df["model"] == m, c].median()) for c in cols},
            }
            for m in comp_models
        ]

    parity: dict[str, Any] = {}
    for suite, rows in (("aba_4000", rows_aba), ("abcab_5800", rows_ext)):
        df_n, df_r = pd.DataFrame(rows), pd.DataFrame(t3_sw[suite]["per_seed_rows"])
        parity[suite] = {}
        for anchor in ("CA_NeuralBTSP", "BoundedDeltaFWP"):
            gn, gr = df_n[df_n["model"] == anchor].sort_values("seed"), df_r[df_r["model"] == anchor].sort_values("seed")
            cols = [c for c in ("return_a_burst100_fpr", "return_b_burst100_fpr", "post_fault_recovery_fpr") if c in gn.columns]
            parity[suite][anchor] = {
                c: {"new_mean": float(gn[c].mean()), "t3_mean": float(gr[c].mean()),
                    "max_seed_abs_diff": float(np.max(np.abs(gn[c].to_numpy(float) - gr[c].to_numpy(float))))}
                for c in cols
            }

    out = {
        "device": str(device), "n_seeds": n_seeds, "pre_init_seeded": True,
        "models": list(comp_models), "parity_vs_btsp_t3_switching_seeded": parity,
        "aba_4000": {"aggregate_stats": _agg(rows_aba), "per_seed_rows": rows_aba},
        "abcab_5800": {"aggregate_stats": _agg(rows_ext), "per_seed_rows": rows_ext, "trajectories": _pack_trajectories(tr_ext, stride=2)},
    }
    atomic_write_json(out, REP / "btsp_postfix_switching_companions.json")
    print(f"[POSTFIX-SWITCH DONE] ({time.perf_counter()-t0:.1f}s)", flush=True)


def cmd_table3c(n_shifts: int = 50) -> None:
    """Recompute seed-42 50-shift circular-shift nulls on Pooled-35 & HAI 22.04 + 3-seed HAI max|W|."""
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    streams = _pooled35_streams()
    recs: dict[str, list[dict[str, Any]]] = {m: [] for m in ("CA_NeuralBTSP", "NeuralBTSP", "NeuralDeltaFWP", "OnlineLOO_NLMS")}
    for idx, (_, ds, ch) in enumerate(streams, start=1):
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w, k_ch = va_w[:n_cal_w], va_w[n_cal_w:], int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)

        torch.manual_seed(42); np.random.seed(42)
        m_nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(dev_gpu)
        m_nb.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p1_epochs=30, p2_epochs=45, seed=42)
        nb_c, nb_h, nb_t = m_nb.score_block(cal_w, True)[0], m_nb.score_block(hold_w, True)[0], m_nb.score_block(te_w, True)[0]

        torch.manual_seed(42); np.random.seed(42)
        m_ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(dev_gpu)
        m_ca.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=42, phase1_source=m_nb)
        ca_c, ca_h, ca_t = m_ca.score_block(cal_w, True)[0], m_ca.score_block(hold_w, True)[0], m_ca.score_block(te_w, True)[0]

        torch.manual_seed(42); np.random.seed(42)
        m_dr = NeuralDeltaFWP(input_dim=k_ch).to(dev_gpu)
        m_dr.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=42, phase1_source=m_nb)
        dr_c, dr_h, dr_t = m_dr.score_block(cal_w)[0], m_dr.score_block(hold_w)[0], m_dr.score_block(te_w)[0]

        nl = OnlineLOO_NLMS(input_dim=k_ch); nl.fit(tr_w, sel_w, q_w)
        nl_c, nl_h, nl_t = nl.score_block(cal_w)[0], nl.score_block(hold_w)[0], nl.score_block(te_w)[0]

        for name, cr, hr, tr_raw, sd_off in (
            ("CA_NeuralBTSP", ca_c, ca_h, ca_t, 3000), ("NeuralBTSP", nb_c, nb_h, nb_t, 2000),
            ("NeuralDeltaFWP", dr_c, dr_h, dr_t, 4000), ("OnlineLOO_NLMS", nl_c, nl_h, nl_t, 1000),
        ):
            _, _, t_pt = _to_trailing_points(cr, hr, tr_raw, len_va, len_test)
            recs[name].append(circ_shift_replicates(t_pt, y_tl, segs, n_shifts=n_shifts, seed=sd_off + idx))
        del m_nb, m_ca, m_dr, nl
        if idx % 10 == 0 or idx == len(streams):
            print(f"[T3C-P35 {idx:2d}/{len(streams)}] {ds}:{ch} ({time.perf_counter()-t0:.1f}s)", flush=True)

    p35_summary = {m: _summarize_cohort_reps(v) for m, v in recs.items()}

    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    gain_floor = float(cfg["model_defaults"]["gain_floor"])
    sp = build_hai_5block_split(HAI_DATA_DIR, cfg, win_c=C, win_s=S)
    k_ch = int(sp["k_channels"])
    tr_w, sel_w, q_w, tests = sp["tr_w"], sp["sel_w"], sp["q_w"], sp["tests"]
    y_pool = np.concatenate([t["y_tl"] for t in tests], axis=0)
    segs_pool, segs_e64, off = [], [], 0
    for t in tests:
        for a, b in _fast_segs(t["y_tl"]):
            segs_pool.append((off + a, off + b))
            segs_e64.append((off + a, off + min(b, a + 64)))
        off += len(t["y_tl"])

    hai_s42_null: dict[str, Any] = {}
    hai_maxw_rows: list[dict[str, Any]] = []
    nl = OnlineLOO_NLMS(input_dim=k_ch, gain_floor=gain_floor); nl.fit(tr_w, sel_w, q_w)
    nl_pairs = [nl.score_block(tf["te_w"]) for tf in tests]
    nl_list, nl_mws = [p[0] for p in nl_pairs], [float(p[1]["max_abs_w"]) for p in nl_pairs]
    del nl

    for sd in SEEDS_3:
        torch.manual_seed(sd); np.random.seed(sd)
        m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(dev_gpu)
        m_v1.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p1_epochs=30, p2_epochs=45, seed=sd)
        v1_p = [m_v1.score_block(tf["te_w"], True) for tf in tests]
        v1_list, v1_mws = [p[0] for p in v1_p], [float(p[1]["max_abs_w"]) for p in v1_p]
        hai_maxw_rows.append({"seed": sd, "arm": "NeuralBTSP_V1", "max_abs_w": float(max(v1_mws)), "per_file_max_w": v1_mws})

        torch.manual_seed(sd); np.random.seed(sd)
        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(dev_gpu)
        m_v2.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=sd, phase1_source=m_v1)
        v2_p = [m_v2.score_block(tf["te_w"], True) for tf in tests]
        v2_list, v2_mws = [p[0] for p in v2_p], [float(p[1]["max_abs_w"]) for p in v2_p]
        hai_maxw_rows.append({"seed": sd, "arm": "CA_NeuralBTSP_V2", "max_abs_w": float(max(v2_mws)), "per_file_max_w": v2_mws})

        torch.manual_seed(sd); np.random.seed(sd)
        m_dr = NeuralDeltaFWP(input_dim=k_ch, gain_floor=gain_floor).to(dev_gpu)
        m_dr.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=sd, phase1_source=m_v1)
        dr_p = [m_dr.score_block(tf["te_w"]) for tf in tests]
        dr_list, dr_mws = [p[0] for p in dr_p], [float(p[1]["max_abs_w"]) for p in dr_p]
        hai_maxw_rows.append({"seed": sd, "arm": "NeuralDeltaFWP", "max_abs_w": float(max(dr_mws)), "per_file_max_w": dr_mws})

        if sd == 42:
            for name, raw_list, sd_off in (("NeuralBTSP", v1_list, 702), ("CA_NeuralBTSP", v2_list, 702), ("NeuralDeltaFWP", dr_list, 703), ("OnlineLOO_NLMS", nl_list, 704)):
                f_scores = [_to_trailing_1d(r, tf["len_test"], sp["win_c"], sp["win_s"]).astype(np.float64) for r, tf in zip(raw_list, tests)]
                sc_pool = np.concatenate(f_scores, axis=0)
                ev = fast_exact_pauc_er(sc_pool, y_pool, segs_pool, (0.05, 0.01))
                ev_e = fast_exact_pauc_er(sc_pool, y_pool, segs_e64, (0.05,))
                rng = np.random.default_rng(sd_off)
                c05, c01, ce64 = np.empty(n_shifts), np.empty(n_shifts), np.empty(n_shifts)
                for b in range(n_shifts):
                    rp = np.concatenate([np.roll(fs, int(rng.integers(1, len(fs)))) for fs in f_scores], axis=0)
                    ce = fast_exact_pauc_er(rp, y_pool, segs_pool, (0.05, 0.01))
                    cee = fast_exact_pauc_er(rp, y_pool, segs_e64, (0.05,))
                    c05[b], c01[b], ce64[b] = ce["exact_pauc_05"], ce["exact_pauc_01"], cee["exact_pauc_05"]
                hai_s42_null[name] = {
                    "obs_05": ev["exact_pauc_05"], "obs_01": ev["exact_pauc_01"], "obs_e64": ev_e["exact_pauc_05"],
                    "circ_05_mean": float(np.mean(c05)), "circ_05_sd": float(np.std(c05, ddof=1)), "excess_05": float(ev["exact_pauc_05"] - np.mean(c05)),
                    "circ_01_mean": float(np.mean(c01)), "circ_01_sd": float(np.std(c01, ddof=1)), "excess_01": float(ev["exact_pauc_01"] - np.mean(c01)),
                    "circ_e64_mean": float(np.mean(ce64)), "circ_e64_sd": float(np.std(ce64, ddof=1)), "excess_e64": float(ev_e["exact_pauc_05"] - np.mean(ce64)),
                }
        del m_v1, m_v2, m_dr
        gc.collect()

    hai_mw_df = pd.DataFrame(hai_maxw_rows)
    hai_mw_summary = {
        arm: {"mean_max_abs_w": float(g["max_abs_w"].mean()), "overall_max_abs_w": float(g["max_abs_w"].max()),
              "per_seed": {int(r["seed"]): float(r["max_abs_w"]) for r in g.to_dict("records")}}
        for arm, g in hai_mw_df.groupby("arm")
    }
    hai_mw_summary["OnlineLOO_NLMS"] = {"mean_max_abs_w": float(max(nl_mws)), "overall_max_abs_w": float(max(nl_mws))}
    atomic_write_json({"n_shifts": n_shifts, "Pooled35_seed42_50shifts": p35_summary, "HAI_22.04_seed42_50shifts": hai_s42_null, "HAI_22.04_3seed_max_abs_w": hai_mw_summary},
                      REP / "btsp_postfix_null_shift_table3c.json")
    print(f"[T3C DONE] ({time.perf_counter()-t0:.1f}s)", flush=True)
