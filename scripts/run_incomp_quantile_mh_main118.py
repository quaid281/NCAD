#!/usr/bin/env python3
"""Stage 2 Frozen-Config Runner: Untouched HAI 22.04 test2..4 & Main-118 (n=118) Benchmark.

Locks frozen model SHA-256 digests, hard-quarantines Holdout-131 & HAI test1.csv, runs HAI
test2..4 first (1 fit/seed on train1..4 -> cal train5 -> hold train6 -> score test2..4 +
pooled_51 + 51-attack localization), then Main-118 with atomic checkpointing & --resume.
"""

from __future__ import annotations

import argparse, gc, hashlib, json, os, sys, time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
import src.models  # noqa: F401
from src.models.incompressible_flow import IncompQuantileMHSuite

from scripts.run_btsp_hai2204_eval import load_hai_csv
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.run_open_fluid_pilot import _eval_arm
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.tnnls_revision.common_eval import DEVELOPMENT_STREAMS, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

DEFAULT_CONFIG = ROOT / "configs" / "incomp_quantile_mh_frozen.json"
DEFAULT_OUT_DIR = ROOT / "reports"
KEY_PAIRS: tuple[tuple[str, str], ...] = (
    ("IncompQuantile_MH", "AdditiveNICE_Quantile_MH"), ("IncompQuantile_MH", "IncompRaw_MH"),
    ("IncompQuantile_MH", "UnconstrainedQuantileConv"), ("IncompQuantile_MH", "UnconstrainedMomentConv"),
    ("IncompQuantile_MH", "UnconstrainedConv_ResOnly"), ("IncompRaw_MH", "AdditiveNICE_Quantile_MH"),
    ("IncompRaw_MH", "UnconstrainedQuantileConv"), ("IncompRaw_MH", "UnconstrainedMomentConv"),
    ("IncompRaw_MH", "UnconstrainedConv_ResOnly"), ("AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv"),
    ("UnconstrainedQuantileConv", "UnconstrainedMomentConv"), ("UnconstrainedQuantileConv", "UnconstrainedConv_ResOnly"),
    ("UnconstrainedMomentConv", "UnconstrainedConv_ResOnly"),
)
SUMMARY_METRICS = ("vus_pr", "vus_roc", "auroc", "pr_auc", "pA@5", "pA@1", "exact_pauc_05", "event_recall", "f1", "test_fpr", "hold_fpr", "n_params", "fit_sec")
PAIRED_METRICS = ("vus_pr", "vus_roc", "auroc", "pA@5", "pA@1", "event_recall", "f1", "test_fpr", "hold_fpr")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_verify_config(cfg_path: Path, root: Path = ROOT) -> dict[str, Any]:
    """Load frozen JSON config and fail closed on SHA-256, arm, or quarantine mismatch."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("frozen_before_evaluation") is not True or cfg.get("quarantine", {}).get("holdout131_quarantined") is not True:
        raise RuntimeError("Config must set frozen_before_evaluation=true and quarantine.holdout131_quarantined=true.")
    if tuple(cfg["arm_names"]) != IncompQuantileMHSuite.ARM_NAMES:
        raise RuntimeError(f"Arm mismatch: config={cfg['arm_names']} vs suite={IncompQuantileMHSuite.ARM_NAMES}")
    src_hashes = cfg.get("source_sha256", {})
    if len(src_hashes) < 3:
        raise RuntimeError("source_sha256 must lock operators.py, mh_operators.py, and mh_suite.py.")
    for rel, expected in src_hashes.items():
        fp = root / rel
        if not fp.exists() or sha256_file(fp) != str(expected).lower():
            raise RuntimeError(f"SHA-256 mismatch or missing locked source: {rel}")
    return cfg


def load_holdout131_streams(cfg: dict[str, Any], root: Path = ROOT) -> set[str]:
    manifest = pd.read_csv(root / cfg["cohorts"]["main118"]["manifest_csv"])
    hold = set(manifest[manifest["cohort"].isin(set(cfg["quarantine"]["forbidden_cohorts"]))]["stream"].astype(str))
    if len(hold) != 131:
        raise RuntimeError(f"Expected 131 Holdout-131 streams in manifest, got {len(hold)}.")
    return hold


def assert_no_holdout_leakage(streams: list[tuple[str, str]], cfg: dict[str, Any], root: Path = ROOT) -> None:
    """Fail closed if any stream belongs to Holdout-131, Dev-19, or GHL."""
    hold131 = load_holdout131_streams(cfg, root)
    forb_ds = {d.lower() for d in cfg["quarantine"]["forbidden_datasets"]}
    for ds, ch in streams:
        key = f"{ds}:{ch}"
        if key in hold131 or ds.lower() in forb_ds:
            raise ValueError(f"QUARANTINE VIOLATION: Holdout-131 stream rejected: {key}")
        if (ds.lower(), str(ch)) in DEVELOPMENT_STREAMS or ds.lower() == "ghl":
            raise ValueError(f"QUARANTINE VIOLATION: Dev/GHL stream rejected from Main-118: {key}")


def load_main118_streams(cfg: dict[str, Any], root: Path = ROOT) -> list[tuple[str, str]]:
    """Load canonical 118-stream Main-118 list cross-checked against streams_141_tier2.txt."""
    m_cfg = cfg["cohorts"]["main118"]
    df = pd.read_csv(root / m_cfg["manifest_csv"], dtype={"dataset": str, "channel": str})
    streams = [(str(r["dataset"]), str(r["channel"])) for r in df[df["cohort"] == m_cfg["cohort_label"]][["dataset", "channel"]].to_dict("records")]
    t2 = [tuple(ln.strip().split(":", 1)) for ln in (root / m_cfg["tier2_manifest_txt"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    t2_nondev = [(d, c) for d, c in t2 if (d.lower(), c) not in DEVELOPMENT_STREAMS]
    exp_n = int(m_cfg["expected_n_streams"])
    if len(streams) != exp_n or set(streams) != set(t2_nondev):
        raise RuntimeError(f"Main-118 manifest mismatch: csv={len(streams)}, tier2_nondev={len(t2_nondev)}, expected={exp_n}")
    assert_no_holdout_leakage(streams, cfg, root)
    return streams


def verify_hai234_config(cfg: dict[str, Any]) -> list[str]:
    """Fail-closed validation of untouched HAI test2..4 files and 51-attack target map."""
    h_cfg, forb = cfg["cohorts"]["hai234"], set(cfg["quarantine"]["forbidden_hai_files"])
    test_files = list(h_cfg["test_files"])
    if len(test_files) != int(h_cfg["expected_n_files"]) or any(f in forb for f in test_files):
        raise ValueError(f"Invalid HAI test2..4 file list: {test_files} (forbidden={sorted(forb)})")
    total = sum(len(h_cfg["attack_targets"][Path(f).stem]) for f in test_files)
    if total != int(h_cfg["expected_attacks_total"]):
        raise ValueError(f"Expected {h_cfg['expected_attacks_total']} HAI test2..4 targets, got {total}")
    return test_files


def build_suite_from_config(cfg: dict[str, Any], seed: int, device: torch.device) -> IncompQuantileMHSuite:
    hp = dict(cfg["model_hyperparameters"])
    hp["horizons"] = tuple(int(h) for h in hp["horizons"])
    hp["mass_grid"] = tuple(float(u) for u in hp["mass_grid"])
    return IncompQuantileMHSuite(**hp, seed=int(seed), device=device)


def dedupe_rows(rows: list[dict[str, Any]], key_cols: tuple[str, ...]) -> list[dict[str, Any]]:
    seen: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in rows:
        seen[tuple(int(r[c]) if c == "seed" else str(r[c]) for c in key_cols)] = r
    return list(seen.values())


def load_main118_resume_state(csv_path: Path, expected_per_pair: int = 12) -> tuple[list[dict[str, Any]], set[tuple[str, int]]]:
    """Deduplicate Main-118 checkpoint CSV and drop any partial (stream, seed) pairs."""
    if not csv_path.exists():
        return [], set()
    rows = dedupe_rows(pd.read_csv(csv_path, dtype={"stream": str, "dataset": str, "arm": str, "rule": str}).to_dict("records"), ("stream", "seed", "arm", "rule"))
    counts: dict[tuple[str, int], int] = {}
    for r in rows:
        if np.isfinite(float(r.get("tau", float("nan")))):
            k = (str(r["stream"]), int(r["seed"]))
            counts[k] = counts.get(k, 0) + 1
    done = {k for k, cnt in counts.items() if cnt == expected_per_pair}
    return [r for r in rows if (str(r["stream"]), int(r["seed"])) in done], done


def load_hai234_resume_state(res_csv: Path, loc_csv: Path, expected_res_per_seed: int = 48, expected_loc_per_seed: int = 255) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int]]:
    """Deduplicate HAI test2..4 CSVs, keeping only fully completed seeds."""
    res_rows = dedupe_rows(pd.read_csv(res_csv, dtype={"stream": str, "arm": str, "rule": str}).to_dict("records"), ("stream", "seed", "arm", "rule")) if res_csv.exists() else []
    loc_rows = dedupe_rows(pd.read_csv(loc_csv, dtype={"test_file": str, "attack_id": str, "arm": str}).to_dict("records"), ("test_file", "attack_id", "arm", "seed")) if loc_csv.exists() else []
    rc: dict[int, int] = {}
    lc: dict[int, int] = {}
    for r in res_rows:
        if np.isfinite(float(r.get("tau", float("nan")))):
            rc[int(r["seed"])] = rc.get(int(r["seed"]), 0) + 1
    for r in loc_rows:
        lc[int(r["seed"])] = lc.get(int(r["seed"]), 0) + 1
    done = {sd for sd, n in rc.items() if n == expected_res_per_seed and lc.get(sd, 0) == expected_loc_per_seed}
    return [r for r in res_rows if int(r["seed"]) in done], [r for r in loc_rows if int(r["seed"]) in done], done


def _eval_arm_clean(spec: dict[str, Any], seed: int, arm: str, cal_s: np.ndarray, hold_s: np.ndarray, te_s: np.ndarray, extra: dict[str, Any]) -> list[dict[str, Any]]:
    rows = _eval_arm(spec, seed, arm, cal_s, hold_s, te_s, {"n_events": int(len(spec["segs"])), **extra})
    if not spec["segs"]:
        for r in rows:
            r["f1"] = float("nan")
    return rows


def _localize_hai_file(test_file: str, arm: str, seed: int, per_sensor: np.ndarray, feat_cols: list[str], segs: list[tuple[int, int]], targets: list[list[Any]]) -> list[dict[str, Any]]:
    if len(segs) != len(targets):
        raise RuntimeError(f"HAI {test_file}: {len(segs)} attack segments != {len(targets)} target entries.")
    col_idx = {c: i for i, c in enumerate(feat_cols)}
    out: list[dict[str, Any]] = []
    for (st, en), (atk_id, t_cols) in zip(segs, targets):
        order = np.argsort(-np.max(per_sensor[st : en + 1], axis=0))
        rmap = {int(c): r + 1 for r, c in enumerate(order)}
        t_ranks = [rmap[col_idx[t]] for t in t_cols if t in col_idx]
        if len(t_ranks) != len(t_cols):
            raise RuntimeError(f"HAI {test_file} {atk_id}: unknown target(s) in {t_cols}")
        br = min(t_ranks)
        out.append({"test_file": test_file, "arm": arm, "seed": int(seed), "attack_id": str(atk_id), "targets": ",".join(t_cols), "best_rank_peak": int(br), "top1_hit": float(br <= 1), "top3_hit": float(br <= 3), "top5_hit": float(br <= 5), "mrr": float(1.0 / br), "top3_pred": ",".join(feat_cols[int(i)] for i in order[:3])})
    return out


def paired_wilcoxon_bootstrap(df_stream: pd.DataFrame, arm_a: str, arm_b: str, n_boot: int = 4000, boot_seed: int = 42) -> dict[str, Any]:
    """Paired Wilcoxon + 95% bootstrap CI on stream-averaged rows."""
    pa, pb = df_stream[df_stream["arm"] == arm_a].set_index("stream"), df_stream[df_stream["arm"] == arm_b].set_index("stream")
    common = sorted(set(pa.index) & set(pb.index))
    res: dict[str, Any] = {"arm_a": arm_a, "arm_b": arm_b, "n_streams": len(common), "metrics": {}}
    rng = np.random.default_rng(boot_seed)
    for m in PAIRED_METRICS:
        if m not in pa.columns:
            continue
        diff = (pa.loc[common, m] - pb.loc[common, m]).to_numpy(dtype=np.float64)
        diff = diff[np.isfinite(diff)]
        if len(diff) == 0:
            continue
        boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
        nz = diff[np.abs(diff) > 1e-12]
        res["metrics"][m] = {
            "n_valid": int(len(diff)), "mean_diff": float(np.mean(diff)), "median_diff": float(np.median(diff)),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "wins": int(np.sum(diff > 1e-9)), "losses": int(np.sum(diff < -1e-9)),
            "wilcoxon_p": float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else float("nan"),
        }
    return res


def summarize_main118(df: pd.DataFrame, cfg: dict[str, Any], elapsed_sec: float) -> dict[str, Any]:
    """Stream-first seed-averaging before overall, Macro9, width-strata, and paired tests."""
    present = [c for c in SUMMARY_METRICS if c in df.columns]
    df_s = df.groupby(["stream", "dataset", "k_channels", "arm", "rule"], as_index=False)[present].mean()
    n_boot, b_seed = int(cfg["protocol"]["bootstrap_resamples"]), int(cfg["protocol"]["bootstrap_seed"])
    out: dict[str, Any] = {"n_streams": int(df_s["stream"].nunique()), "seeds": sorted(int(s) for s in df["seed"].unique()), "n_rows": int(len(df)), "elapsed_sec": float(elapsed_sec), "rules": {}}
    for rule in cfg["protocol"]["threshold_rules"]:
        sub = df_s[df_s["rule"] == rule]
        per_ds = sub.groupby(["dataset", "arm"], as_index=False)[present].mean()
        w_dict = {}
        for label, (k_lo, k_hi) in cfg["cohorts"]["main118"]["width_strata"].items():
            ws = sub[(sub["k_channels"] >= int(k_lo)) & (sub["k_channels"] <= int(k_hi))]
            w_dict[label] = {
                "n_streams": int(ws["stream"].nunique()),
                "means": ws.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                "paired": [paired_wilcoxon_bootstrap(ws, a, b, n_boot=n_boot, boot_seed=b_seed) for a, b in KEY_PAIRS],
            }
        out["rules"][rule] = {
            "overall_stream_mean": sub.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            "macro9_dataset_mean": per_ds.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            "per_dataset": per_ds.to_dict("records"), "width_strata": w_dict,
            "paired_overall": [paired_wilcoxon_bootstrap(sub, a, b, n_boot=n_boot, boot_seed=b_seed) for a, b in KEY_PAIRS],
        }
    return out


def summarize_hai234(df_res: pd.DataFrame, df_loc: pd.DataFrame, cfg: dict[str, Any], elapsed_sec: float) -> dict[str, Any]:
    present = [c for c in SUMMARY_METRICS if c in df_res.columns]
    out: dict[str, Any] = {
        "n_test_files": int(cfg["cohorts"]["hai234"]["expected_n_files"]),
        "n_attacks_total": int(cfg["cohorts"]["hai234"]["expected_attacks_total"]),
        "seeds": sorted(int(s) for s in df_res["seed"].unique()), "elapsed_sec": float(elapsed_sec), "rules": {},
    }
    for rule in cfg["protocol"]["threshold_rules"]:
        sub = df_res[df_res["rule"] == rule]
        pf = sub[sub["stream"] != "HAI_22_04:pooled_51"].groupby(["stream", "arm"], as_index=False)[present].mean()
        out["rules"][rule] = {
            "pooled_51": sub[sub["stream"] == "HAI_22_04:pooled_51"].groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            "mean_of_3_files": pf.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            "per_file": pf.to_dict("records"),
        }
    if not df_loc.empty:
        lcols = ["top1_hit", "top3_hit", "top5_hit", "mrr"]
        atk_avg = df_loc.groupby(["test_file", "attack_id", "arm"], as_index=False)[lcols].mean()
        out["localization_overall_51"] = atk_avg.groupby("arm", as_index=False)[lcols].mean().sort_values("top3_hit", ascending=False).to_dict("records")
        out["localization_per_file"] = atk_avg.groupby(["test_file", "arm"], as_index=False)[lcols].mean().to_dict("records")
    return out


def run_hai234(cfg: dict[str, Any], seeds: list[int], device: torch.device, out_dir: Path, *, resume: bool = True) -> dict[str, Any]:
    """Fit ONCE per seed on train1..4, calibrate on train5, hold on train6, score test2..4 + localization."""
    test_files, h_cfg, sl = verify_hai234_config(cfg), cfg["cohorts"]["hai234"], int(cfg["protocol"]["align_slice"])
    data_dir = ROOT / h_cfg["data_dir"]
    res_csv, loc_csv, sum_json = out_dir / "incomp_quantile_mh_hai234_results.csv", out_dir / "incomp_quantile_mh_hai234_loc.csv", out_dir / "incomp_quantile_mh_hai234_summary.json"
    res_rows, loc_rows, done_seeds = load_hai234_resume_state(res_csv, loc_csv) if resume else ([], [], set())
    todo, t_all = [sd for sd in seeds if sd not in done_seeds], time.perf_counter()

    if todo:
        fit_segs, feat_cols = [], None
        for fn in h_cfg["fit_files"]:
            x, y, cols = load_hai_csv(data_dir / fn)
            assert not np.any(y > 0) and (feat_cols is None or cols == feat_cols), f"Invalid {fn}"
            feat_cols = cols
            fit_segs.append(np.ascontiguousarray(x, dtype=np.float64))
        x_cal, yc, cc = load_hai_csv(data_dir / h_cfg["cal_file"])
        x_hold, yh, ch = load_hai_csv(data_dir / h_cfg["hold_file"])
        assert feat_cols is not None and cc == feat_cols and ch == feat_cols and not np.any(yc > 0) and not np.any(yh > 0)
        x_cal_f, x_hold_f = np.ascontiguousarray(x_cal, dtype=np.float64), np.ascontiguousarray(x_hold, dtype=np.float64)
        tests = []
        for fn in test_files:
            xt, yt, ct = load_hai_csv(data_dir / fn)
            assert ct == feat_cols, f"Schema mismatch in {fn}"
            y_tl, stem = (yt[sl:] > 0).astype(np.int8), Path(fn).stem
            tests.append({"stem": stem, "stream": f"HAI_22_04:{stem}", "x_raw": np.ascontiguousarray(xt, dtype=np.float64), "y_tl": y_tl, "segs": _fast_segs(y_tl), "targets": h_cfg["attack_targets"][stem]})
        k_ch = len(feat_cols)
        pooled_y, pooled_segs, off = np.concatenate([td["y_tl"] for td in tests], axis=0), [], 0
        for td in tests:
            pooled_segs.extend([(a + off, b + off) for a, b in td["segs"]])
            off += len(td["y_tl"])
        pooled_spec = {"cohort": "HAI-test234", "stream": "HAI_22_04:pooled_51", "dataset": "HAI_22_04", "k_channels": k_ch, "y_tl": pooled_y, "segs": pooled_segs}

        for sd in todo:
            t0 = time.perf_counter()
            suite = build_suite_from_config(cfg, sd, device).fit(fit_segs)
            dt_fit, p_counts = float(time.perf_counter() - t0), suite.arm_param_counts
            cal_map = {k: v[sl:] for k, v in suite.score_all_arms(x_cal_f).items()}
            hold_map = {k: v[sl:] for k, v in suite.score_all_arms(x_hold_f).items()}
            te_scores: dict[str, dict[str, np.ndarray]] = {}
            for td in tests:
                te_a, te_ps = suite.score_all_arms(td["x_raw"], return_per_sensor=True)
                te_scores[td["stem"]] = {k: v[sl:] for k, v in te_a.items()}
                for arm_name, ps_arr in te_ps.items():
                    loc_rows.extend(_localize_hai_file(td["stem"], arm_name, sd, ps_arr[sl:], feat_cols, td["segs"], td["targets"]))
            for arm in IncompQuantileMHSuite.ARM_NAMES:
                extra = {"n_params": int(p_counts[arm]), "fit_sec": dt_fit, **{k: float(v) for k, v in suite.metrics_fit_.items()}}
                for td in tests:
                    sp = {"cohort": "HAI-test234", "stream": td["stream"], "dataset": "HAI_22_04", "k_channels": k_ch, "y_tl": td["y_tl"], "segs": td["segs"]}
                    res_rows.extend(_eval_arm_clean(sp, sd, arm, cal_map[arm], hold_map[arm], te_scores[td["stem"]][arm], extra))
                res_rows.extend(_eval_arm_clean(pooled_spec, sd, arm, cal_map[arm], hold_map[arm], np.concatenate([te_scores[td["stem"]][arm] for td in tests], axis=0), extra))
            res_rows = dedupe_rows(res_rows, ("stream", "seed", "arm", "rule"))
            loc_rows = dedupe_rows(loc_rows, ("test_file", "attack_id", "arm", "seed"))
            atomic_write_csv(pd.DataFrame(res_rows), res_csv)
            atomic_write_csv(pd.DataFrame(loc_rows), loc_csv)
            print(f"[HAI-test234] seed={sd} complete ({time.perf_counter()-t0:.1f}s; fit={dt_fit:.1f}s)", flush=True)
            del suite
            gc.collect()

    summary = summarize_hai234(pd.DataFrame(res_rows), pd.DataFrame(loc_rows), cfg, time.perf_counter() - t_all)
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[HAI-test234] DONE -> {sum_json}", flush=True)
    return summary


def run_main118(cfg: dict[str, Any], seeds: list[int], device: torch.device, out_dir: Path, *, resume: bool = True) -> dict[str, Any]:
    """Run all 6 frozen arms across canonical 118 Main-118 streams with atomic checkpointing."""
    streams, sl = load_main118_streams(cfg), int(cfg["protocol"]["align_slice"])
    out_csv, sum_json = out_dir / "incomp_quantile_mh_main118_results.csv", out_dir / "incomp_quantile_mh_main118_summary.json"
    rows, done = load_main118_resume_state(out_csv) if resume else ([], set())
    t_all = time.perf_counter()
    print(f"[Main-118] {len(streams)} streams x seeds={seeds} (resumed={len(done)} pairs) device={device}", flush=True)

    for idx, (ds, ch) in enumerate(streams, start=1):
        sname = f"{ds}:{ch}"
        todo = [sd for sd in seeds if (sname, int(sd)) not in done]
        if not todo:
            continue
        train, test, y_full = load_stream(ds, ch)
        n_tot = len(train)
        n_val = int(n_tot * 0.35)
        n_fit = (n_tot - n_val) - max(416, int(n_tot * 0.22))
        x_fit, x_va, x_te = np.ascontiguousarray(train[:n_fit], dtype=np.float64), np.ascontiguousarray(train[-n_val:], dtype=np.float64), np.ascontiguousarray(test, dtype=np.float64)
        h_s, y_tl = (len(x_va) - sl) // 2, (y_full[sl:] > 0).astype(np.int8)
        spec = {"cohort": "Main-118", "stream": sname, "dataset": ds, "k_channels": int(train.shape[1]), "y_tl": y_tl, "segs": _fast_segs(y_tl)}

        for sd in todo:
            t0 = time.perf_counter()
            suite = build_suite_from_config(cfg, sd, device).fit([x_fit])
            dt_fit, p_counts = float(time.perf_counter() - t0), suite.arm_param_counts
            va_arms, te_arms = suite.score_all_arms(x_va), suite.score_all_arms(x_te)
            brief: dict[str, float] = {}
            for arm in IncompQuantileMHSuite.ARM_NAMES:
                extra = {"n_params": int(p_counts[arm]), "fit_sec": dt_fit, **{k: float(v) for k, v in suite.metrics_fit_.items()}}
                ev = _eval_arm_clean(spec, sd, arm, va_arms[arm][sl:][:h_s], va_arms[arm][sl:][h_s + S :], te_arms[arm][sl:], extra)
                rows.extend(ev)
                brief[arm] = float(ev[0]["vus_pr"])
            rows = dedupe_rows(rows, ("stream", "seed", "arm", "rule"))
            done.add((sname, int(sd)))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[{idx:03d}/118] {sname:28s} (K={spec['k_channels']:2d}, sd={sd}, {time.perf_counter()-t0:.1f}s) VUS-PR: IQ={brief['IncompQuantile_MH']:.3f} NQ={brief['AdditiveNICE_Quantile_MH']:.3f} IR={brief['IncompRaw_MH']:.3f} SQ={brief['UnconstrainedQuantileConv']:.3f} SM={brief['UnconstrainedMomentConv']:.3f} RS={brief['UnconstrainedConv_ResOnly']:.3f}", flush=True)
            del suite
            gc.collect()

    summary = summarize_main118(pd.DataFrame(rows), cfg, time.perf_counter() - t_all)
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[Main-118] DONE in {time.perf_counter()-t_all:.1f}s -> {sum_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Stage 2 frozen runner for untouched HAI test2..4 and Main-118.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--cohorts", nargs="+", choices=("main118", "hai234"), default=["hai234", "main118"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--main118-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--hai-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    cfg = load_and_verify_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    req = set(args.cohorts)
    if "hai234" in req:
        run_hai234(cfg, list(args.seeds or args.hai_seeds or cfg["cohorts"]["hai234"]["default_seeds"]), device, args.out_dir, resume=args.resume)
    if "main118" in req:
        run_main118(cfg, list(args.seeds or args.main118_seeds or cfg["cohorts"]["main118"]["default_seeds"]), device, args.out_dir, resume=args.resume)


if __name__ == "__main__":
    main()
