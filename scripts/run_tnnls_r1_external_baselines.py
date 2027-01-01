#!/usr/bin/env python3
"""IEEE TNNLS R1 Experiment A: External SOTA & Normalizing-Flow Baselines on HAI 22.04 + Dev-19.

Evaluates 5 strictly causal external comparators (PCA_SPE, Mahalanobis_LW, Conditional_RealNVP,
TranAD, TimesNet_Causal) under the EXACT frozen protocol (align_slice=319, cal0.005 & SPOT,
zero point-adjustment, VUS-PR/ROC, pA@5, pA@1, ER, F1, hFPR, tFPR, FA/hr, detection latency,
guard=ALL & guard=NONE parity, plus HAI 51-attack operational localization).
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
import src.models  # noqa: F401

from scripts._tnnls_r1_ablation_helpers import localize_hai_operational, summarize_operational_loc
from scripts._tnnls_r1_external_models import (
    CausalExternalPreprocessor,
    ConditionalRealNVPExternal,
    MahalanobisLWExternal,
    PCASPEExternal,
    TimesNetCausalExternal,
    TranADExternal,
    assemble_external_guard,
    run_causality_and_flow_audit,
)
from scripts.run_incomp_quantile_mh_main118 import (
    DEFAULT_CONFIG, DEFAULT_OUT_DIR, SUMMARY_METRICS, dedupe_rows, load_and_verify_config,
)
from scripts.run_laminar_paired_benchmarks import S
from scripts.run_open_fluid_pilot import _load_dev19_spec
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.run_tnnls_r1_hai_parity_and_ablations import OP_METRICS, _eval_with_ops, _load_hai_bundle, _verify_locked_sources
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json, load_streams_19

EXT_ARMS: tuple[str, ...] = ("PCA_SPE", "Mahalanobis_LW", "Conditional_RealNVP", "TranAD", "TimesNet_Causal")
DET_ARMS: frozenset[str] = frozenset({"PCA_SPE", "Mahalanobis_LW"})
EXT_GUARDS: tuple[str, ...] = ("ALL", "NONE")


def _fit_one_arm(arm: str, tr_xc: list[np.ndarray], va_xc: list[np.ndarray], seed: int, device: torch.device, epochs: int) -> tuple[Any, float]:
    t0 = time.perf_counter()
    if arm == "PCA_SPE":
        mdl = PCASPEExternal().fit(tr_xc, va_xc)
    elif arm == "Mahalanobis_LW":
        mdl = MahalanobisLWExternal().fit(tr_xc, va_xc)
    elif arm == "Conditional_RealNVP":
        mdl = ConditionalRealNVPExternal(epochs=epochs, seed=seed, device=device).fit(tr_xc, va_xc)
    elif arm == "TranAD":
        mdl = TranADExternal(epochs=epochs, seed=seed, device=device).fit(tr_xc, va_xc)
    elif arm == "TimesNet_Causal":
        mdl = TimesNetCausalExternal(epochs=epochs, seed=seed, device=device).fit(tr_xc, va_xc)
    else:
        raise ValueError(f"Unknown arm: {arm!r}")
    return mdl, float(time.perf_counter() - t0)


def _score_arm_on_prep(arm: str, mdl: Any, prep_out: dict[str, Any], sl: int) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    if arm in ("TranAD", "TimesNet_Causal"):
        s_act, ps_s = mdl.score(prep_out["xc"], start_idx=sl)
    else:
        s_act, ps_s = mdl.score(prep_out["xc"])
    return s_act, ps_s, float(time.perf_counter() - t0)


def _summarize_hai_external(df_res: pd.DataFrame, df_loc: pd.DataFrame, cfg: dict[str, Any], audit: dict[str, Any], elapsed: float) -> dict[str, Any]:
    present = [c for c in (*SUMMARY_METRICS, *OP_METRICS, "score_sec", "mean_abs_logdet_J", "max_abs_logdet_J") if c in df_res.columns]
    out: dict[str, Any] = {
        "experiment": "tnnls_r1_external_baselines_hai234",
        "sha256_verified": _verify_locked_sources(cfg),
        "causality_audit": audit,
        "seeds": sorted(int(s) for s in df_res["seed"].unique()),
        "arms": list(EXT_ARMS),
        "elapsed_sec": float(elapsed),
        "guard_modes": {},
    }
    for gm in EXT_GUARDS:
        sub_g = df_res[df_res["guard_mode"] == gm]
        loc_g = df_loc[df_loc["guard_mode"] == gm]
        rules_d: dict[str, Any] = {}
        for rule in cfg["protocol"]["threshold_rules"]:
            sub = sub_g[sub_g["rule"] == rule]
            pf = sub[sub["stream"] != "HAI_22_04:pooled_51"].groupby(["stream", "arm"], as_index=False)[present].mean()
            p51 = sub[sub["stream"] == "HAI_22_04:pooled_51"]
            p51_mean = p51.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False)
            p51_sd = p51.groupby("arm")[["vus_pr", "vus_roc", "f1", "event_recall", "fa_ep_per_hour"]].std(ddof=1).add_prefix("seed_sd_").reset_index()
            rules_d[rule] = {
                "pooled_51": p51_mean.merge(p51_sd, on="arm", how="left").to_dict("records"),
                "mean_of_3_files": pf.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                "per_file": pf.to_dict("records"),
            }
        out["guard_modes"][gm] = {
            "rules": rules_d,
            "localization_51": summarize_operational_loc(loc_g, ("arm",)),
            "localization_per_file": summarize_operational_loc(loc_g, ("test_file", "arm")),
        }
    return out


def run_hai234_external(
    cfg: dict[str, Any], seeds: list[int], epochs: int, device: torch.device, out_dir: Path, audit: dict[str, Any], *, resume: bool = True
) -> dict[str, Any]:
    t_all = time.perf_counter()
    print(f"\n=== [EXP A-1] External Baselines on HAI 22.04 test2..4 (seeds={seeds}, epochs={epochs}) ===", flush=True)
    bundle = _load_hai_bundle(cfg)
    sl, feat_cols, k_ch, tests, pooled_spec = int(bundle["sl"]), bundle["feat_cols"], int(bundle["k_ch"]), bundle["tests"], bundle["pooled_spec"]

    res_csv = out_dir / "tnnls_r1_external_baselines_hai234.csv"
    loc_csv = out_dir / "tnnls_r1_external_baselines_hai234_loc.csv"
    sum_json = out_dir / "tnnls_r1_external_baselines_hai234.json"

    res_rows = pd.read_csv(res_csv, dtype={"guard_mode": str, "stream": str, "arm": str, "rule": str}).to_dict("records") if (resume and res_csv.exists()) else []
    loc_rows = pd.read_csv(loc_csv, dtype={"guard_mode": str, "test_file": str, "attack_id": str, "arm": str}).to_dict("records") if (resume and loc_csv.exists()) else []
    done = {(str(r["arm"]), int(r["seed"])) for r in res_rows if r.get("guard_mode") == "NONE" and r.get("stream") == "HAI_22_04:pooled_51" and r.get("rule") == "cal0.005"}

    prep = CausalExternalPreprocessor(center_win=int(cfg["model_hyperparameters"]["center_win"]))
    tr_xc, va_xc = prep.fit(bundle["fit_segs"])
    assert prep.const_mask_ is not None
    const_set = {feat_cols[i] for i in np.flatnonzero(prep.const_mask_)}
    cal_p, hold_p = prep.transform(bundle["x_cal"]), prep.transform(bundle["x_hold"])
    te_p = {td["stem"]: prep.transform(td["x_raw"]) for td in tests}

    det_cache: dict[str, tuple[Any, float, dict[str, tuple[np.ndarray, np.ndarray]], float]] = {}

    for arm in EXT_ARMS:
        for sd in seeds:
            if (arm, int(sd)) in done:
                continue
            t0 = time.perf_counter()
            if arm in DET_ARMS and arm in det_cache:
                mdl, dt_fit, raw_scores, dt_sc = det_cache[arm]
            else:
                mdl, dt_fit = _fit_one_arm(arm, tr_xc, va_xc, sd, device, epochs)
                sc_cal, ps_cal, t1 = _score_arm_on_prep(arm, mdl, cal_p, sl)
                sc_hld, ps_hld, t2 = _score_arm_on_prep(arm, mdl, hold_p, sl)
                raw_scores = {"cal": (sc_cal, ps_cal), "hold": (sc_hld, ps_hld)}
                dt_sc = t1 + t2
                for td in tests:
                    s_t, ps_t, dt_t = _score_arm_on_prep(arm, mdl, te_p[td["stem"]], sl)
                    raw_scores[td["stem"]] = (s_t, ps_t)
                    dt_sc += dt_t
                if arm in DET_ARMS:
                    det_cache[arm] = (mdl, dt_fit, raw_scores, dt_sc)

            # Bonus: exact input-gradient localization for Conditional_RealNVP on test2..4
            grad_ps_map: dict[str, np.ndarray] = {}
            if arm == "Conditional_RealNVP" and isinstance(mdl, ConditionalRealNVPExternal):
                for td in tests:
                    grad_ps_map[td["stem"]] = mdl.score_grad_attribution(te_p[td["stem"]]["xc"])

            extra_base: dict[str, Any] = {
                "n_params": int(mdl.n_params_),
                "fit_sec": float(dt_fit),
                "score_sec": float(dt_sc),
                "mean_abs_logdet_J": float(mdl.va_mean_abs_logdet_) if isinstance(mdl, ConditionalRealNVPExternal) else float("nan"),
                "max_abs_logdet_J": float(mdl.va_max_abs_logdet_) if isinstance(mdl, ConditionalRealNVPExternal) else float("nan"),
            }

            p51_vpr_none = float("nan")
            for gm in EXT_GUARDS:
                cal_s, _ = assemble_external_guard(cal_p, *raw_scores["cal"], gm)
                hld_s, _ = assemble_external_guard(hold_p, *raw_scores["hold"], gm)
                cal_sl, hld_sl = cal_s[sl:], hld_s[sl:]
                te_s_map: dict[str, np.ndarray] = {}
                for td in tests:
                    st_name = td["stem"]
                    te_s, te_ps = assemble_external_guard(te_p[st_name], *raw_scores[st_name], gm)
                    te_s_sl, te_ps_sl = te_s[sl:], te_ps[sl:]
                    te_s_map[st_name] = te_s_sl
                    spec_f = {"cohort": "HAI-test234", "stream": td["stream"], "dataset": "HAI_22_04", "k_channels": k_ch, "y_tl": td["y_tl"], "segs": td["segs"]}
                    ev = _eval_with_ops(spec_f, sd, arm, cal_sl, hld_sl, te_s_sl, {"guard_mode": gm, **extra_base})
                    res_rows.extend(ev)
                    tau_cal = float(ev[0]["tau"])
                    loc_rows.extend(localize_hai_operational(st_name, arm, gm, sd, te_ps_sl, te_s_sl, tau_cal, feat_cols, td["segs"], td["targets"], const_set))
                    if st_name in grad_ps_map:
                        _, g_full = assemble_external_guard(te_p[st_name], raw_scores[st_name][0], grad_ps_map[st_name], gm)
                        loc_rows.extend(localize_hai_operational(st_name, "Conditional_RealNVP_GradLoc", gm, sd, g_full[sl:], te_s_sl, tau_cal, feat_cols, td["segs"], td["targets"], const_set))

                pooled_te = np.concatenate([te_s_map[td["stem"]] for td in tests], axis=0)
                ev_p = _eval_with_ops(pooled_spec, sd, arm, cal_sl, hld_sl, pooled_te, {"guard_mode": gm, **extra_base})
                res_rows.extend(ev_p)
                if gm == "NONE":
                    p51_vpr_none = float(ev_p[0]["vus_pr"])

            res_rows = dedupe_rows(res_rows, ("guard_mode", "stream", "seed", "arm", "rule"))
            loc_rows = dedupe_rows(loc_rows, ("guard_mode", "test_file", "attack_id", "arm", "seed"))
            atomic_write_csv(pd.DataFrame(res_rows), res_csv)
            atomic_write_csv(pd.DataFrame(loc_rows), loc_csv)
            print(
                f"[HAI-EXT] {arm:20s} sd={sd} | fit={dt_fit:5.1f}s score={dt_sc:5.1f}s | params={mdl.n_params_:7,d} | "
                f"pooled51 VUS-PR(NONE)={p51_vpr_none:.4f}",
                flush=True,
            )
            if arm not in DET_ARMS:
                del mdl
                gc.collect()

    df_res, df_loc = pd.DataFrame(res_rows), pd.DataFrame(loc_rows)
    summary = _summarize_hai_external(df_res, df_loc, cfg, audit, float(time.perf_counter() - t_all))
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[EXP A-1] HAI DONE in {summary['elapsed_sec']:.1f}s -> {sum_json}", flush=True)
    return summary


def _summarize_dev19_external(df_res: pd.DataFrame, cfg: dict[str, Any], audit: dict[str, Any], elapsed: float) -> dict[str, Any]:
    present = [c for c in (*SUMMARY_METRICS, *OP_METRICS, "score_sec", "mean_abs_logdet_J", "max_abs_logdet_J") if c in df_res.columns]
    out: dict[str, Any] = {
        "experiment": "tnnls_r1_external_baselines_dev19",
        "sha256_verified": _verify_locked_sources(cfg),
        "causality_audit": audit,
        "n_streams": int(df_res["stream"].nunique()),
        "seeds": sorted(int(s) for s in df_res["seed"].unique()),
        "arms": list(EXT_ARMS),
        "elapsed_sec": float(elapsed),
        "guard_modes": {},
    }
    for gm in EXT_GUARDS:
        sub_g = df_res[df_res["guard_mode"] == gm]
        df_s = sub_g.groupby(["stream", "dataset", "k_channels", "arm", "rule"], as_index=False)[present].mean()
        rules_d: dict[str, Any] = {}
        for rule in cfg["protocol"]["threshold_rules"]:
            sub_st = df_s[df_s["rule"] == rule]
            sub_raw = sub_g[sub_g["rule"] == rule]
            by_seed = sub_raw.groupby(["seed", "arm"])[["vus_pr", "vus_roc", "f1", "hold_fpr", "test_fpr"]].mean().reset_index()
            sd_tbl = by_seed.groupby("arm")[["vus_pr", "vus_roc", "f1", "hold_fpr", "test_fpr"]].std(ddof=1).add_prefix("seed_sd_").reset_index()
            ov = sub_st.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).merge(sd_tbl, on="arm", how="left")
            per_ds = sub_st.groupby(["dataset", "arm"], as_index=False)[present].mean()
            rules_d[rule] = {
                "overall_stream_mean": ov.to_dict("records"),
                "macro6_dataset_mean": per_ds.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                "per_dataset": per_ds.to_dict("records"),
            }
        out["guard_modes"][gm] = {"rules": rules_d}
    return out


def run_dev19_external(
    cfg: dict[str, Any], seeds: list[int], epochs: int, device: torch.device, out_dir: Path, audit: dict[str, Any], *, resume: bool = True
) -> dict[str, Any]:
    t_all = time.perf_counter()
    streams = load_streams_19()
    print(f"\n=== [EXP A-2] External Baselines on Dev-19 (n={len(streams)}, seeds={seeds}, epochs={epochs}) ===", flush=True)
    res_csv = out_dir / "tnnls_r1_external_baselines_dev19.csv"
    sum_json = out_dir / "tnnls_r1_external_baselines_dev19.json"

    res_rows = pd.read_csv(res_csv, dtype={"guard_mode": str, "stream": str, "dataset": str, "arm": str, "rule": str}).to_dict("records") if (resume and res_csv.exists()) else []
    done = {(str(r["stream"]), str(r["arm"]), int(r["seed"])) for r in res_rows if r.get("guard_mode") == "NONE" and r.get("rule") == "cal0.005"}

    for idx, (ds, ch) in enumerate(streams, start=1):
        sname = f"{ds}:{ch}"
        if all((sname, arm, int(sd)) in done for arm in EXT_ARMS for sd in seeds):
            continue
        spec = _load_dev19_spec(ds, ch)
        sl, h_s = int(spec["align_slice"]), int(spec["h_s"])
        prep = CausalExternalPreprocessor(center_win=int(cfg["model_hyperparameters"]["center_win"]))
        tr_xc, va_xc = prep.fit(spec["x_fit_segments"])
        va_p, te_p = prep.transform(spec["x_va_raw"]), prep.transform(spec["x_te_raw"])

        det_cache: dict[str, tuple[Any, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}
        brief: dict[str, list[float]] = {a: [] for a in EXT_ARMS}

        for arm in EXT_ARMS:
            for sd in seeds:
                if (sname, arm, int(sd)) in done:
                    continue
                if arm in DET_ARMS and arm in det_cache:
                    mdl, dt_fit, va_s0, va_ps0, te_s0, te_ps0, dt_sc = det_cache[arm]
                else:
                    mdl, dt_fit = _fit_one_arm(arm, tr_xc, va_xc, sd, device, epochs)
                    va_s0, va_ps0, t1 = _score_arm_on_prep(arm, mdl, va_p, sl)
                    te_s0, te_ps0, t2 = _score_arm_on_prep(arm, mdl, te_p, sl)
                    dt_sc = t1 + t2
                    if arm in DET_ARMS:
                        det_cache[arm] = (mdl, dt_fit, va_s0, va_ps0, te_s0, te_ps0, dt_sc)

                extra_base: dict[str, Any] = {
                    "n_params": int(mdl.n_params_),
                    "fit_sec": float(dt_fit),
                    "score_sec": float(dt_sc),
                    "mean_abs_logdet_J": float(mdl.va_mean_abs_logdet_) if isinstance(mdl, ConditionalRealNVPExternal) else float("nan"),
                    "max_abs_logdet_J": float(mdl.va_max_abs_logdet_) if isinstance(mdl, ConditionalRealNVPExternal) else float("nan"),
                }
                for gm in EXT_GUARDS:
                    va_s, _ = assemble_external_guard(va_p, va_s0, va_ps0, gm)
                    te_s, _ = assemble_external_guard(te_p, te_s0, te_ps0, gm)
                    ev = _eval_with_ops(spec, sd, arm, va_s[sl:][:h_s], va_s[sl:][h_s + S :], te_s[sl:], {"guard_mode": gm, **extra_base})
                    res_rows.extend(ev)
                    if gm == "NONE":
                        brief[arm].append(float(ev[0]["vus_pr"]))
                done.add((sname, arm, int(sd)))
                if arm not in DET_ARMS:
                    del mdl
                    gc.collect()

        res_rows = dedupe_rows(res_rows, ("guard_mode", "stream", "seed", "arm", "rule"))
        atomic_write_csv(pd.DataFrame(res_rows), res_csv)
        msg = " ".join(f"{a[:6]}={np.mean(brief[a]):.3f}" for a in EXT_ARMS if brief[a])
        print(f"[DEV19-EXT {idx:02d}/{len(streams)}] {sname:22s} (K={spec['k_channels']:2d}, k_s={prep.splitter.k_s:2d}, {time.perf_counter()-t_all:5.1f}s) VUS-PR(NONE): {msg}", flush=True)

    df_res = pd.DataFrame(res_rows)
    summary = _summarize_dev19_external(df_res, cfg, audit, float(time.perf_counter() - t_all))
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[EXP A-2] Dev-19 DONE in {summary['elapsed_sec']:.1f}s -> {sum_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="IEEE TNNLS R1 Experiment A: External SOTA & Flow Baselines.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--cohorts", nargs="+", choices=("hai234", "dev19"), default=["hai234", "dev19"])
    ap.add_argument("--hai-seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--dev19-seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    cfg = load_and_verify_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    print(f"[EXP A] SHA-256 lock OK | device={device} | running causality audit...", flush=True)
    audit = run_causality_and_flow_audit(device)
    print("[EXP A] Causality & RealNVP non-volume-preserving audit PASSED:", flush=True)
    for k, v in audit["baselines"].items():
        print(f"  {k:20s}: pre_diff={v['pre_shock_max_abs_diff_score']:.2e} post_diff={v['post_shock_max_abs_diff_score']:.3f}", flush=True)

    req = set(args.cohorts)
    if "hai234" in req:
        run_hai234_external(cfg, list(args.hai_seeds), int(args.epochs), device, args.out_dir, audit, resume=args.resume)
    if "dev19" in req:
        run_dev19_external(cfg, list(args.dev19_seeds), int(args.epochs), device, args.out_dir, audit, resume=args.resume)


if __name__ == "__main__":
    main()
