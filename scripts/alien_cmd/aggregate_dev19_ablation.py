#!/usr/bin/env python3
"""Canonical Dev-19 Aggregator & Falsification Gate for Alien-Space Command Ablations.

Loads the frozen Dev-19 canonical baselines (`reports/alien_btsp_dev19_pilot.csv` and
`reports/alien_student_t_ablation_dev19.csv`) alongside the three Dev-19 ablation
outputs:
  - `reports/alien_cmd_scoring_dev19.csv`
  - `reports/alien_cmd_film_dev19.csv`
  - `reports/alien_cmd_laguerre_dev19.csv`

Enforces strict [INV-FROZEN-DEV-ONLY] cohort integrity (exact 19 Dev-19 streams,
zero non-Dev-19 rows, exact 19x3 = 57 coverage per primary arm, zero NaNs/non-finites),
computes stream-level seed-averaged metrics across All Dev-19 (n=19), SMAP+MSL (n=10),
and Non-Spacecraft (n=9), runs paired stream-level Wilcoxon signed-rank tests with
2000-resample bootstrap 95% CIs and Holm-Bonferroni correction against both
`CA-NeuralBTSP` (Resolvent) and `CA-CauchyNLL`, evaluates Go/No-Go falsification
gates, and atomically writes `reports/alien_cmd_dev19_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Preserve canonical import order (src.models before scripts.*).
import src.models  # noqa: F401
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs


def atomic_write_json(payload: dict[str, Any], target: Path) -> None:
    """Write JSON atomically via a PID-scoped temporary file, fsync, and os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)

MANIFEST_PATH = ROOT / "reports" / "dataset_manifest_282.csv"
NASA_LABELS_CSV = ROOT / "mTSBench_data" / "smap_msl_labeled_anomalies.csv"
PILOT_CSV = ROOT / "reports" / "alien_btsp_dev19_pilot.csv"
STT_CSV = ROOT / "reports" / "alien_student_t_ablation_dev19.csv"
SCORING_CSV = ROOT / "reports" / "alien_cmd_scoring_dev19.csv"
FILM_CSV = ROOT / "reports" / "alien_cmd_film_dev19.csv"
LAGUERRE_CSV = ROOT / "reports" / "alien_cmd_laguerre_dev19.csv"
OUT_JSON = ROOT / "reports" / "alien_cmd_dev19_summary.json"

SEEDS: tuple[int, ...] = (42, 123, 456)
SPACECRAFT_DATASETS: frozenset[str] = frozenset(("SMAP", "MSL"))
CORE_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr",
)
AUX_METRICS: tuple[str, ...] = ("max_w", "fit_s", "score_s", "ms_per_step")
CONTRAST_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr",
)
PILOT_BASELINE_ARMS: tuple[str, ...] = (
    "CA-NeuralBTSP",
    "H_sig-Clip",
    "Online LOO NLMS",
    "Online LOO RLS",
    "Delta-Rule Control",
    "CauchyStudentTBTSP",
)


def load_dev19_manifest() -> tuple[set[str], dict[str, str], list[dict[str, str]]]:
    """Return exact 19 Dev-19 stream keys, stream->dataset map, and stream metadata records."""
    df = pd.read_csv(MANIFEST_PATH)
    dev = df[df["cohort"] == "Dev-19"]
    if len(dev) != 19 or set(dev["cohort"].unique()) != {"Dev-19"}:
        raise RuntimeError(f"Expected exactly 19 Dev-19 streams in manifest, got {len(dev)}.")
    records = dev[["stream", "dataset", "channel"]].to_dict(orient="records")
    recs = [{"stream": str(r["stream"]), "dataset": str(r["dataset"]), "channel": str(r["channel"])} for r in records]
    s_map = {r["stream"]: r["dataset"] for r in recs}
    return set(s_map.keys()), s_map, recs


def analytical_random_pauc(segs: list[tuple[int, int]], early_h: int = 64) -> dict[str, float]:
    """Exact analytical expected pAUC_ER of an i.i.d. random detector given post-warmup segment lengths."""
    if not segs:
        return {"chance_pauc5": float("nan"), "chance_pauc1": float("nan"), "chance_early64": float("nan")}
    lens = np.array([max(1, int(b - a)) for a, b in segs], dtype=np.float64)
    lens_e64 = np.minimum(lens, float(early_h))

    def _exp(arr: np.ndarray, alpha: float) -> float:
        return float(np.mean(1.0 - (1.0 - (1.0 - alpha) ** (arr + 1.0)) / (alpha * (arr + 1.0))))

    return {
        "chance_pauc5": _exp(lens, 0.05),
        "chance_pauc1": _exp(lens, 0.01),
        "chance_early64": _exp(lens_e64, 0.05),
    }


def _parse_nasa_anomaly_class(cls_str: str) -> str:
    """Parse NASA labeled_anomalies.csv class list into 'point', 'contextual', or 'mixed'."""
    items = [s.strip().strip("'\"") for s in str(cls_str).strip("[]").split(",") if s.strip()]
    uniq = set(items)
    if uniq == {"point"}:
        return "point"
    if uniq == {"contextual"}:
        return "contextual"
    return "mixed"


def build_dev19_stream_metadata(dev19_recs: list[dict[str, str]]) -> pd.DataFrame:
    """Compute exact analytical chance baselines and SMAP/MSL Point vs. Contextual labels strictly on Dev-19."""
    nasa_df = pd.read_csv(NASA_LABELS_CSV)
    nasa_map = {
        (str(r["spacecraft"]), str(r["chan_id"])): _parse_nasa_anomaly_class(str(r["class"]))
        for r in nasa_df.to_dict(orient="records")
    }
    meta_rows: list[dict[str, Any]] = []
    for r in dev19_recs:
        ds, ch, s_key = r["dataset"], r["channel"], r["stream"]
        _, _, y = load_stream(ds, ch)
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        ch_stats = analytical_random_pauc(segs)
        lens = [max(1, int(b - a)) for a, b in segs]
        sc_class = nasa_map.get((ds, ch), "non_spacecraft") if ds in SPACECRAFT_DATASETS else "non_spacecraft"
        meta_rows.append({
            "stream": s_key,
            "dataset": ds,
            "channel": ch,
            "sc_class": sc_class,
            "n_segs": int(len(segs)),
            "mean_seg_len": float(np.mean(lens)) if lens else 0.0,
            **ch_stats,
        })
    return pd.DataFrame(meta_rows)


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(np.asarray(pvals, dtype=np.float64), kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, float(pvals[int(idx)]) * float(m - rank))
        adj[int(idx)] = min(1.0, running)
    return [float(x) for x in adj]


def _wilcoxon_with_ci(a: np.ndarray, b: np.ndarray, seed: int = 42) -> dict[str, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[ok], b[ok]
    if len(aa) < 2:
        return {
            "n_streams": int(len(aa)),
            "cand_mean": float("nan"),
            "base_mean": float("nan"),
            "diff_mean": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "p_raw": 1.0,
        }
    diff = aa - bb
    p_raw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(2000, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {
        "n_streams": int(len(aa)),
        "cand_mean": float(np.mean(aa)),
        "base_mean": float(np.mean(bb)),
        "diff_mean": float(np.mean(diff)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_raw": p_raw,
    }


def _resolve_arm_column(df: pd.DataFrame, source_tag: str) -> pd.Series:
    """Resolve a canonical unique arm identifier per row without mutating inputs."""
    cols = set(df.columns)
    if "arm" in cols:
        arm_s = df["arm"].astype(str)
        has_dup = df.duplicated(subset=["stream", "seed", "arm"]).any()
        if not has_dup:
            return arm_s
        for extra in ("head", "scoring_head", "variant", "pole", "a_pole"):
            if extra in cols:
                cand = arm_s + "__" + df[extra].astype(str)
                if not df.assign(_cand=cand).duplicated(subset=["stream", "seed", "_cand"]).any():
                    return cand
        raise ValueError(f"[{source_tag}] Duplicate (stream, seed, arm) rows could not be disambiguated.")
    if "predictor" in cols and "head" in cols:
        return df["predictor"].astype(str) + "__" + df["head"].astype(str)
    if "model" in cols and "head" in cols:
        return df["model"].astype(str) + "__" + df["head"].astype(str)
    if "method" in cols:
        return df["method"].astype(str)
    raise ValueError(f"[{source_tag}] Cannot identify arm column from columns={sorted(cols)}.")


def _normalize_ablation_df(
    df: pd.DataFrame,
    source_tag: str,
    dev19_streams: set[str],
    stream_to_ds: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate Dev-19 cohort integrity and separate primary 57-row arms from auxiliary sweeps."""
    missing_cols = [c for c in ("stream", "seed", *CORE_METRICS) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"[{source_tag}] Missing required columns: {missing_cols}")

    work = df.copy()
    work["stream"] = work["stream"].astype(str)
    work["seed"] = work["seed"].astype(int)
    if "dataset" not in work.columns:
        work["dataset"] = work["stream"].map(stream_to_ds)
    else:
        work["dataset"] = work["dataset"].astype(str)

    # Strict [INV-FROZEN-DEV-ONLY] cohort check
    streams_found = set(work["stream"].unique())
    foreign_streams = sorted(streams_found - dev19_streams)
    if foreign_streams:
        raise ValueError(f"[{source_tag}] [INV-FROZEN-DEV-ONLY] VIOLATION: non-Dev-19 streams found: {foreign_streams}")
    if "cohort" in work.columns:
        cohorts = sorted(work["cohort"].dropna().astype(str).unique().tolist())
        if cohorts != ["Dev-19"]:
            raise ValueError(f"[{source_tag}] [INV-FROZEN-DEV-ONLY] VIOLATION: cohorts={cohorts}")

    # Separate auxiliary single-seed sweeps (e.g., pole sensitivity or 1-seed NLMS controls) if flagged
    aux_mask = np.zeros(len(work), dtype=bool)
    if "sweep" in work.columns:
        sweep_vals = work["sweep"].astype(str).str.lower()
        aux_mask = ~sweep_vals.isin({"main", "primary", "dev19", "ablation", "nan", ""})

    work["arm_id"] = _resolve_arm_column(work, source_tag)
    work["source"] = source_tag

    # Check non-finite values across ALL rows (primary + auxiliary)
    metric_arr = work[list(CORE_METRICS)].to_numpy(dtype=np.float64)
    n_nonfinite = int(np.sum(~np.isfinite(metric_arr)))
    if n_nonfinite > 0:
        bad_counts = {c: int(np.sum(~np.isfinite(work[c].to_numpy(dtype=np.float64)))) for c in CORE_METRICS}
        raise ValueError(f"[{source_tag}] Found {n_nonfinite} NaN/non-finite core metric values: {bad_counts}")

    primary = work[~aux_mask].copy()
    auxiliary = work[aux_mask].copy()

    # Further detect single-seed classical/sensitivity arms only if they have exact 19 rows on seed 42
    arm_audit: dict[str, Any] = {}
    promote_to_aux: list[str] = []
    expected_pairs = {(s, sd) for s in dev19_streams for sd in SEEDS}

    for arm_name, grp in primary.groupby("arm_id"):
        pairs = set(zip(grp["stream"].tolist(), grp["seed"].tolist()))
        seeds_present = sorted(int(s) for s in grp["seed"].unique())
        n_rows = int(len(grp))
        n_unique_pairs = int(len(pairs))
        dup_count = n_rows - n_unique_pairs
        if dup_count > 0:
            raise ValueError(f"[{source_tag}] Arm '{arm_name}' has {dup_count} duplicate (stream, seed) rows.")
        is_full_57 = (n_rows == 57) and (pairs == expected_pairs)
        is_single_seed_19 = (n_rows == 19) and (seeds_present == [42]) and (set(grp["stream"].unique()) == dev19_streams)
        arm_audit[str(arm_name)] = {
            "n_rows": n_rows,
            "n_streams": int(grp["stream"].nunique()),
            "seeds": seeds_present,
            "exact_57_coverage": is_full_57,
            "single_seed_19_aux": is_single_seed_19,
        }
        if not is_full_57:
            if is_single_seed_19:
                promote_to_aux.append(str(arm_name))
            else:
                missing_n = len(expected_pairs - pairs)
                raise ValueError(
                    f"[{source_tag}] Arm '{arm_name}' failed exact 19x3=57 coverage: "
                    f"n_rows={n_rows}, seeds={seeds_present}, missing_pairs={missing_n}."
                )

    if promote_to_aux:
        extra_aux = primary[primary["arm_id"].isin(promote_to_aux)].copy()
        auxiliary = pd.concat([auxiliary, extra_aux], ignore_index=True)
        primary = primary[~primary["arm_id"].isin(promote_to_aux)].copy()

    keep_cols = ["source", "arm_id", "stream", "dataset", "seed", *CORE_METRICS]
    for ac in AUX_METRICS:
        if ac in primary.columns:
            keep_cols.append(ac)
    primary_out = primary[keep_cols].copy()
    aux_cols = [c for c in keep_cols if c in auxiliary.columns]
    aux_out = auxiliary[aux_cols].copy() if not auxiliary.empty else pd.DataFrame(columns=keep_cols)

    meta = {
        "source": source_tag,
        "total_rows": int(len(work)),
        "primary_arms": sorted(primary_out["arm_id"].unique().tolist()),
        "auxiliary_arms": sorted(aux_out["arm_id"].unique().tolist()) if not aux_out.empty else [],
        "n_nonfinite_core": n_nonfinite,
        "arm_coverage": arm_audit,
    }
    return primary_out, aux_out, meta


def load_canonical_baselines(
    dev19_streams: set[str],
    stream_to_ds: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load frozen Dev-19 canonical baselines from pilot + student-t CSVs."""
    pilot = pd.read_csv(PILOT_CSV)
    stt = pd.read_csv(STT_CSV)

    frames: list[pd.DataFrame] = []
    for arm in PILOT_BASELINE_ARMS:
        sub = pilot[pilot["arm"] == arm].copy()
        sub["arm_id"] = arm
        sub["source"] = "canonical_pilot"
        frames.append(sub)

    for pred, nu, label in (
        ("CA-NeuralBTSP", 1.0, "CA-CauchyNLL"),
        ("CA-NeuralBTSP", 2.0, "CA-CoordStT-nu2"),
        ("Online LOO NLMS", 1.0, "NLMS-CauchyNLL"),
    ):
        sub = stt[
            (stt["predictor"] == pred)
            & (stt["head"] == "CoordDamp_StT_Fixed")
            & (np.isclose(stt["nu"].astype(float), nu))
        ].copy()
        sub["arm_id"] = label
        sub["source"] = "canonical_student_t"
        frames.append(sub)

    raw_base = pd.concat(frames, ignore_index=True)
    # Cross-check pilot CA-NeuralBTSP vs student-t Resolvent_L2
    p_ca = pilot[pilot["arm"] == "CA-NeuralBTSP"].sort_values(["stream", "seed"]).reset_index(drop=True)
    s_ca = stt[
        (stt["predictor"] == "CA-NeuralBTSP") & (stt["head"] == "Resolvent_L2")
    ].sort_values(["stream", "seed"]).reset_index(drop=True)
    parity_diffs = {
        c: float(np.max(np.abs(p_ca[c].to_numpy(dtype=np.float64) - s_ca[c].to_numpy(dtype=np.float64))))
        for c in CORE_METRICS
    }

    # Validate exact 57-row coverage and zero NaNs
    expected_pairs = {(s, sd) for s in dev19_streams for sd in SEEDS}
    for arm_name, grp in raw_base.groupby("arm_id"):
        pairs = set(zip(grp["stream"].astype(str).tolist(), grp["seed"].astype(int).tolist()))
        if len(grp) != 57 or pairs != expected_pairs:
            raise RuntimeError(f"Canonical baseline '{arm_name}' failed 57-row Dev-19 check (n={len(grp)}).")
        if not np.all(np.isfinite(grp[list(CORE_METRICS)].to_numpy(dtype=np.float64))):
            raise RuntimeError(f"Canonical baseline '{arm_name}' has non-finite metrics.")

    keep_cols = ["source", "arm_id", "stream", "dataset", "seed", *CORE_METRICS]
    for ac in AUX_METRICS:
        if ac in raw_base.columns:
            keep_cols.append(ac)
    out = raw_base[keep_cols].copy()
    out["dataset"] = out["stream"].map(stream_to_ds)
    return out, {"pilot_vs_stt_resolvent_max_diff": parity_diffs, "n_baseline_arms": int(out["arm_id"].nunique())}


def summarize_slice(
    stream_avg: pd.DataFrame,
    arm_order: list[str],
    chance_info: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate stream-level seed-averaged metrics including fpr_p95 and excess over analytical chance."""
    rows: list[dict[str, Any]] = []
    for arm in arm_order:
        g = stream_avg[stream_avg["arm_id"] == arm]
        if g.empty:
            continue
        rec: dict[str, Any] = {
            "arm": arm,
            "source": str(g["source"].iloc[0]),
            "n_streams": int(len(g)),
        }
        for m in CORE_METRICS:
            rec[m] = float(g[m].mean())
        rec["fpr_p95"] = float(np.percentile(g["test_fpr"].to_numpy(dtype=np.float64), 95.0))
        rec["hold_fpr_p95"] = float(np.percentile(g["hold_fpr"].to_numpy(dtype=np.float64), 95.0))
        if chance_info is not None:
            rec["chance_pauc5"] = float(chance_info["chance_pauc5"])
            rec["chance_pauc1"] = float(chance_info["chance_pauc1"])
            rec["chance_early64"] = float(chance_info["chance_early64"])
            rec["excess_pauc5"] = float(rec["pauc5"] - chance_info["chance_pauc5"])
            rec["excess_pauc1"] = float(rec["pauc1"] - chance_info["chance_pauc1"])
            rec["beats_chance_pauc5"] = bool(rec["pauc5"] > chance_info["chance_pauc5"])
            rec["beats_chance_pauc1"] = bool(rec["pauc1"] > chance_info["chance_pauc1"])
        for ac in AUX_METRICS:
            if ac in g.columns and np.any(np.isfinite(g[ac].to_numpy(dtype=np.float64))):
                rec[ac] = float(np.nanmean(g[ac].to_numpy(dtype=np.float64)))
        rows.append(rec)
    return rows


def summarize_dataset_macro(
    stream_avg: pd.DataFrame,
    arm_order: list[str],
    chance_macro: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Equal-weight dataset macro mean across the 6 Dev-19 datasets."""
    per_ds = stream_avg.groupby(["source", "arm_id", "dataset"], as_index=False)[list(CORE_METRICS)].mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    for arm in arm_order:
        g = per_ds[per_ds["arm_id"] == arm]
        if g.empty:
            continue
        rec: dict[str, Any] = {
            "arm": arm,
            "source": str(g["source"].iloc[0]),
            "n_datasets": int(len(g)),
        }
        for m in CORE_METRICS:
            rec[m] = float(g[m].mean())
        if chance_macro is not None:
            rec["chance_pauc5"] = float(chance_macro["chance_pauc5"])
            rec["chance_pauc1"] = float(chance_macro["chance_pauc1"])
            rec["excess_pauc5"] = float(rec["pauc5"] - chance_macro["chance_pauc5"])
            rec["excess_pauc1"] = float(rec["pauc1"] - chance_macro["chance_pauc1"])
        rows.append(rec)
    return rows


def compute_wilcoxon_contrasts(
    stream_avg: pd.DataFrame,
    cand_arms: list[str],
    ref_arms: tuple[str, ...],
    slice_name: str,
) -> list[dict[str, Any]]:
    """Compute paired stream-level Wilcoxon tests + Holm-Bonferroni per (ref, metric)."""
    results: list[dict[str, Any]] = []
    for ref in ref_arms:
        ref_df = stream_avg[stream_avg["arm_id"] == ref].set_index("stream")
        if ref_df.empty:
            continue
        for metric in CONTRAST_METRICS:
            block: list[dict[str, Any]] = []
            for cand in cand_arms:
                if cand == ref:
                    continue
                cand_df = stream_avg[stream_avg["arm_id"] == cand].set_index("stream")
                common = cand_df.index.intersection(ref_df.index)
                res = _wilcoxon_with_ci(
                    cand_df.loc[common, metric].to_numpy(dtype=np.float64),
                    ref_df.loc[common, metric].to_numpy(dtype=np.float64),
                )
                block.append({
                    "slice": slice_name,
                    "cand_arm": cand,
                    "ref_arm": ref,
                    "metric": metric,
                    **res,
                })
            for row, ph in zip(block, _holm_bonferroni([r["p_raw"] for r in block])):
                row["p_holm"] = ph
            results.extend(block)
    return results


def evaluate_go_nogo_gates(
    slice_tables: dict[str, list[dict[str, Any]]],
    cand_arms: list[str],
    fpr_tol: float = 0.0025,
    nsc_tol: float = 0.005,
) -> list[dict[str, Any]]:
    """Evaluate strict Dev-19 Falsification Go/No-Go criteria for each candidate arm.

    Criteria to advance an arm to untouched Main-118 / HAI testing:
      1. Beats BOTH CA-NeuralBTSP (Resolvent) AND CA-CauchyNLL on SMAP+MSL
         (higher pauc5 AND higher pauc1) OR on All Dev-19 (higher pauc5 AND higher pauc1).
      2. Does not degrade Non-Spacecraft (pauc5 and pauc1 within -0.005 of CA-CauchyNLL
         and >= CA-NeuralBTSP - 0.005).
      3. Preserves false-alarm control on All Dev-19 and SMAP+MSL (hold_fpr <= ref + 0.25pp,
         test_fpr <= ref + 0.25pp, fpr_p95 <= ref + 1.0pp vs max(CA-NeuralBTSP, CA-CauchyNLL)).
      4. Strictly beats classical controls (`Online LOO NLMS` and `NLMS-CauchyNLL`) on
         both All Dev-19 and SMAP+MSL `pauc5` & `pauc1`.
    """
    by_slice: dict[str, dict[str, dict[str, Any]]] = {
        sname: {r["arm"]: r for r in rows} for sname, rows in slice_tables.items()
    }
    res_all = by_slice["all_dev19"]["CA-NeuralBTSP"]
    cau_all = by_slice["all_dev19"]["CA-CauchyNLL"]
    nlms_all = by_slice["all_dev19"]["Online LOO NLMS"]
    nlms_c_all = by_slice["all_dev19"]["NLMS-CauchyNLL"]

    res_sc = by_slice["smap_msl"]["CA-NeuralBTSP"]
    cau_sc = by_slice["smap_msl"]["CA-CauchyNLL"]
    nlms_sc = by_slice["smap_msl"]["Online LOO NLMS"]
    nlms_c_sc = by_slice["smap_msl"]["NLMS-CauchyNLL"]

    res_nsc = by_slice["non_spacecraft"]["CA-NeuralBTSP"]
    cau_nsc = by_slice["non_spacecraft"]["CA-CauchyNLL"]

    p95_tol = 0.01  # 1.0 percentage point
    verdicts: list[dict[str, Any]] = []
    for arm in cand_arms:
        a_all = by_slice["all_dev19"][arm]
        a_sc = by_slice["smap_msl"][arm]
        a_nsc = by_slice["non_spacecraft"][arm]

        beats_both_sc = (
            a_sc["pauc5"] > max(res_sc["pauc5"], cau_sc["pauc5"])
            and a_sc["pauc1"] > max(res_sc["pauc1"], cau_sc["pauc1"])
        )
        beats_both_all = (
            a_all["pauc5"] > max(res_all["pauc5"], cau_all["pauc5"])
            and a_all["pauc1"] > max(res_all["pauc1"], cau_all["pauc1"])
        )
        preserves_nsc = (
            a_nsc["pauc5"] >= min(res_nsc["pauc5"], cau_nsc["pauc5"]) - nsc_tol
            and a_nsc["pauc5"] >= cau_nsc["pauc5"] - nsc_tol
            and a_nsc["pauc1"] >= cau_nsc["pauc1"] - nsc_tol
        )
        preserves_fpr = (
            a_all["hold_fpr"] <= max(res_all["hold_fpr"], cau_all["hold_fpr"]) + fpr_tol
            and a_all["test_fpr"] <= max(res_all["test_fpr"], cau_all["test_fpr"]) + fpr_tol
            and a_all["fpr_p95"] <= max(res_all["fpr_p95"], cau_all["fpr_p95"]) + p95_tol
            and a_sc["hold_fpr"] <= max(res_sc["hold_fpr"], cau_sc["hold_fpr"]) + fpr_tol
            and a_sc["test_fpr"] <= max(res_sc["test_fpr"], cau_sc["test_fpr"]) + fpr_tol
            and a_sc["fpr_p95"] <= max(res_sc["fpr_p95"], cau_sc["fpr_p95"]) + p95_tol
        )
        beats_classical = (
            a_all["pauc5"] > max(nlms_all["pauc5"], nlms_c_all["pauc5"])
            and a_all["pauc1"] > max(nlms_all["pauc1"], nlms_c_all["pauc1"])
            and a_sc["pauc5"] > max(nlms_sc["pauc5"], nlms_c_sc["pauc5"])
            and a_sc["pauc1"] > max(nlms_sc["pauc1"], nlms_c_sc["pauc1"])
        )
        go = bool((beats_both_sc or beats_both_all) and preserves_nsc and preserves_fpr and beats_classical)
        verdicts.append({
            "arm": arm,
            "source": a_all["source"],
            "go": go,
            "beats_both_smap_msl": bool(beats_both_sc),
            "beats_both_all_dev19": bool(beats_both_all),
            "preserves_non_spacecraft": bool(preserves_nsc),
            "preserves_fpr_and_p95": bool(preserves_fpr),
            "beats_classical_controls": bool(beats_classical),
            "delta_all_pauc5_vs_cauchy": float(a_all["pauc5"] - cau_all["pauc5"]),
            "delta_all_pauc1_vs_cauchy": float(a_all["pauc1"] - cau_all["pauc1"]),
            "delta_sc_pauc5_vs_cauchy": float(a_sc["pauc5"] - cau_sc["pauc5"]),
            "delta_sc_pauc1_vs_cauchy": float(a_sc["pauc1"] - cau_sc["pauc1"]),
            "delta_nsc_pauc5_vs_cauchy": float(a_nsc["pauc5"] - cau_nsc["pauc5"]),
            "delta_nsc_pauc1_vs_cauchy": float(a_nsc["pauc1"] - cau_nsc["pauc1"]),
            "delta_all_tfpr_pp_vs_cauchy": float(100.0 * (a_all["test_fpr"] - cau_all["test_fpr"])),
            "delta_all_p95_pp_vs_cauchy": float(100.0 * (a_all["fpr_p95"] - cau_all["fpr_p95"])),
        })
    return verdicts


def _print_table(title: str, rows: list[dict[str, Any]], chance: dict[str, float] | None = None) -> None:
    print(f"\n=== {title} ===")
    if chance is not None:
        print(
            f"  [Analytical i.i.d. Chance] pAUC5={chance['chance_pauc5']:.4f}  "
            f"pAUC1={chance['chance_pauc1']:.4f}  E64={chance['chance_early64']:.4f}"
        )
    print(f"{'Arm':34s} | {'pAUC5':>6s} {'pAUC1':>6s} {'E64':>6s} {'ER':>6s} {'F1':>6s} {'tFPR%':>6s} {'hFPR%':>6s} {'p95%':>6s}")
    for r in rows:
        print(
            f"{r['arm'][:34]:34s} | {r['pauc5']:.4f} {r['pauc1']:.4f} {r['early64']:.4f} "
            f"{r['event_rec']:.4f} {r['point_f1']:.4f} {100.0 * r['test_fpr']:6.2f} "
            f"{100.0 * r['hold_fpr']:6.2f} {100.0 * r['fpr_p95']:6.2f}"
        )


def aggregate_dev19(
    scoring_csv: Path = SCORING_CSV,
    film_csv: Path = FILM_CSV,
    laguerre_csv: Path = LAGUERRE_CSV,
    out_json: Path = OUT_JSON,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Run full Dev-19 audit, aggregation, chance baselines, Wilcoxon testing, and Go/No-Go evaluation."""
    dev19_streams, stream_to_ds, dev19_recs = load_dev19_manifest()
    stream_meta_df = build_dev19_stream_metadata(dev19_recs)
    base_df, base_audit = load_canonical_baselines(dev19_streams, stream_to_ds)

    ablation_sources = (
        ("scoring", scoring_csv),
        ("film", film_csv),
        ("laguerre", laguerre_csv),
    )
    primary_frames: list[pd.DataFrame] = [base_df]
    aux_frames: list[pd.DataFrame] = []
    source_audits: dict[str, Any] = {"baselines": base_audit}
    cand_arms: list[str] = []

    for tag, csv_path in ablation_sources:
        if not csv_path.exists():
            if allow_missing:
                source_audits[tag] = {"status": "missing_allowed", "path": str(csv_path)}
                continue
            raise FileNotFoundError(f"Required ablation CSV not found: {csv_path}")
        raw = pd.read_csv(csv_path)
        prim, aux, meta = _normalize_ablation_df(raw, tag, dev19_streams, stream_to_ds)
        # Disambiguate if an ablation script also re-emitted baseline names
        existing = set(pd.concat(primary_frames, ignore_index=True)["arm_id"].unique())
        overlap = sorted(set(prim["arm_id"].unique()) & existing)
        if overlap:
            prim = prim.copy()
            prim["arm_id"] = prim["arm_id"].where(~prim["arm_id"].isin(overlap), tag + "::" + prim["arm_id"])
            meta["disambiguated_arms"] = overlap
        primary_frames.append(prim)
        if not aux.empty:
            aux_frames.append(aux)
        source_audits[tag] = meta
        cand_arms.extend(sorted(prim["arm_id"].unique().tolist()))

    all_primary = pd.concat(primary_frames, ignore_index=True)
    stream_avg = all_primary.groupby(["source", "arm_id", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    sc_class_map = {str(r["stream"]): str(r["sc_class"]) for r in stream_meta_df.to_dict(orient="records")}
    stream_avg["sc_class"] = stream_avg["stream"].map(sc_class_map)

    base_order = list(PILOT_BASELINE_ARMS) + ["CA-CauchyNLL", "CA-CoordStT-nu2", "NLMS-CauchyNLL"]
    arm_order = base_order + cand_arms

    slice_masks = {
        "all_dev19": stream_meta_df["stream"].tolist(),
        "smap_msl": stream_meta_df[stream_meta_df["dataset"].isin(SPACECRAFT_DATASETS)]["stream"].tolist(),
        "smap_msl_point": stream_meta_df[stream_meta_df["sc_class"] == "point"]["stream"].tolist(),
        "smap_msl_contextual": stream_meta_df[stream_meta_df["sc_class"] == "contextual"]["stream"].tolist(),
        "smap_msl_mixed": stream_meta_df[stream_meta_df["sc_class"] == "mixed"]["stream"].tolist(),
        "smap_msl_contextual_or_mixed": stream_meta_df[stream_meta_df["sc_class"].isin(["contextual", "mixed"])]["stream"].tolist(),
        "non_spacecraft": stream_meta_df[~stream_meta_df["dataset"].isin(SPACECRAFT_DATASETS)]["stream"].tolist(),
    }

    slice_chance: dict[str, dict[str, Any]] = {}
    slices: dict[str, pd.DataFrame] = {}
    for sname, s_list in slice_masks.items():
        m_sub = stream_meta_df[stream_meta_df["stream"].isin(s_list)]
        slice_chance[sname] = {
            "n_streams": int(len(m_sub)),
            "streams": sorted(m_sub["stream"].tolist()),
            "chance_pauc5": float(m_sub["chance_pauc5"].mean()),
            "chance_pauc1": float(m_sub["chance_pauc1"].mean()),
            "chance_early64": float(m_sub["chance_early64"].mean()),
        }
        slices[sname] = stream_avg[stream_avg["stream"].isin(s_list)]

    ds_chance = stream_meta_df.groupby("dataset", as_index=False)[["chance_pauc5", "chance_pauc1", "chance_early64"]].mean()
    macro_chance = {
        "n_datasets": int(len(ds_chance)),
        "chance_pauc5": float(ds_chance["chance_pauc5"].mean()),
        "chance_pauc1": float(ds_chance["chance_pauc1"].mean()),
        "chance_early64": float(ds_chance["chance_early64"].mean()),
    }

    slice_tables = {
        sname: summarize_slice(sdf, arm_order, chance_info=slice_chance[sname])
        for sname, sdf in slices.items()
    }
    macro_table = summarize_dataset_macro(stream_avg, arm_order, chance_macro=macro_chance)

    ref_arms = ("CA-NeuralBTSP", "CA-CauchyNLL", "Online LOO NLMS", "NLMS-CauchyNLL")
    wilcoxon_slices = ("all_dev19", "smap_msl", "smap_msl_point", "smap_msl_contextual", "non_spacecraft")
    wilcoxon_by_slice = {
        sname: compute_wilcoxon_contrasts(slices[sname], cand_arms, ref_arms, sname)
        for sname in wilcoxon_slices
    }
    go_nogo = evaluate_go_nogo_gates(slice_tables, cand_arms) if cand_arms else []

    aux_summary: list[dict[str, Any]] = []
    if aux_frames:
        aux_all = pd.concat(aux_frames, ignore_index=True)
        aux_s = aux_all.groupby(["source", "arm_id", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        aux_order = sorted(aux_s["arm_id"].unique().tolist())
        aux_summary = summarize_slice(aux_s, aux_order, chance_info=slice_chance["all_dev19"])

    payload: dict[str, Any] = {
        "audit": {
            "cohort": "Dev-19",
            "n_streams": 19,
            "n_spacecraft": 10,
            "n_spacecraft_point": int(slice_chance["smap_msl_point"]["n_streams"]),
            "n_spacecraft_contextual": int(slice_chance["smap_msl_contextual"]["n_streams"]),
            "n_spacecraft_mixed": int(slice_chance["smap_msl_mixed"]["n_streams"]),
            "n_non_spacecraft": 9,
            "seeds": list(SEEDS),
            "expected_rows_per_primary_arm": 57,
            "sources": source_audits,
            "n_candidate_arms": len(cand_arms),
        },
        "analytical_chance_baselines": {
            "by_slice": slice_chance,
            "dataset_macro": macro_chance,
            "per_stream": stream_meta_df.to_dict(orient="records"),
        },
        "slices": slice_tables,
        "dataset_macro": macro_table,
        "wilcoxon_contrasts": wilcoxon_by_slice,
        "go_nogo_gates": go_nogo,
        "go_arms": [v["arm"] for v in go_nogo if v["go"]],
        "auxiliary_single_seed_summary": aux_summary,
    }
    atomic_write_json(payload, out_json)
    return payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Aggregate and falsify Alien-Space Command Dev-19 ablations.")
    ap.add_argument("--scoring-csv", type=Path, default=SCORING_CSV)
    ap.add_argument("--film-csv", type=Path, default=FILM_CSV)
    ap.add_argument("--laguerre-csv", type=Path, default=LAGUERRE_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--allow-missing", action="store_true", help="Allow missing ablation CSVs during partial dry-runs.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    summary = aggregate_dev19(
        scoring_csv=args.scoring_csv,
        film_csv=args.film_csv,
        laguerre_csv=args.laguerre_csv,
        out_json=args.out_json,
        allow_missing=args.allow_missing,
    )
    chance_map = summary["analytical_chance_baselines"]["by_slice"]
    for title, key in (
        ("All Dev-19 (n=19)", "all_dev19"),
        ("SMAP+MSL (n=10)", "smap_msl"),
        ("SMAP+MSL Point (n=5)", "smap_msl_point"),
        ("SMAP+MSL Contextual (n=4)", "smap_msl_contextual"),
        ("SMAP+MSL Mixed (n=1: MSL:C-1)", "smap_msl_mixed"),
        ("Non-Spacecraft (n=9)", "non_spacecraft"),
    ):
        _print_table(title, summary["slices"][key], chance=chance_map[key])
    if summary["go_nogo_gates"]:
        print(f"\nGO arms passing all Dev-19 gates: {summary['go_arms'] or 'NONE'}")
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
