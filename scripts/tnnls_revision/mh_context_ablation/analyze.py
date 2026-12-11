#!/usr/bin/env python3
"""Paired Statistical Analyzer & Promotion Gate for Multi-Horizon Context Ablation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tnnls_revision.common_eval import atomic_write_json
from scripts.tnnls_revision.mh_context_ablation.models import ALL_ARMS

CAL_METRICS = (
    "pauc_er_05",
    "pauc_er_01",
    "pr_auc",
    "event_recall",
    "er_excess_perm",
    "f1",
    "test_fpr",
    "hold_fpr",
    "fa_ep_1k_test",
    "er_short",
    "er_sust",
    "late_step_rec_sust",
)


def _boot_ci_10k(vals: np.ndarray, seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(10000, arr.size))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _wilcoxon_p(diffs: np.ndarray) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2 or np.allclose(arr, 0.0):
        return 1.0
    return float(stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)


def _load_shards(pattern: str, out_dir: Path) -> pd.DataFrame:
    files = sorted(out_dir.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _paired_summary(df_cal: pd.DataFrame, df_post01: pd.DataFrame, df_post05: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scorer in ("128Dial_RelTrans", "ZCA_Softmax"):
        s_cal = df_cal[df_cal["scorer"] == scorer].copy()
        if s_cal.empty:
            continue
        p01_map = {
            (r["dataset"], r["channel"], int(r["seed"]), r["arm"]): r["event_recall"]
            for r in df_post01[df_post01["scorer"] == scorer].to_dict(orient="records")
        }
        p05_map = {
            (r["dataset"], r["channel"], int(r["seed"]), r["arm"]): r["event_recall"]
            for r in df_post05[df_post05["scorer"] == scorer].to_dict(orient="records")
        }
        s_recs = s_cal.to_dict(orient="records")
        for r in s_recs:
            k = (r["dataset"], r["channel"], int(r["seed"]), r["arm"])
            r["er_f01"] = p01_map.get(k, float("nan"))
            r["er_f05"] = p05_map.get(k, float("nan"))
        s_df = pd.DataFrame(s_recs)

        base_keys = {(r["dataset"], r["channel"], int(r["seed"])) for r in s_df[s_df["arm"] == "Base_SingleCtx"].to_dict(orient="records")}
        scorer_out: dict[str, Any] = {}
        metrics = (*CAL_METRICS, "er_f01", "er_f05")

        for arm in ALL_ARMS:
            sub = s_df[s_df["arm"] == arm]
            if sub.empty:
                continue
            arm_keys = {(r["dataset"], r["channel"], int(r["seed"])) for r in sub.to_dict(orient="records")}
            shared_keys = base_keys & arm_keys if arm != "Base_SingleCtx" else base_keys
            if not shared_keys:
                continue

            sub_p = sub[sub.apply(lambda r: (r["dataset"], r["channel"], int(r["seed"])) in shared_keys, axis=1)]
            base_p = s_df[(s_df["arm"] == "Base_SingleCtx") & s_df.apply(lambda r: (r["dataset"], r["channel"], int(r["seed"])) in shared_keys, axis=1)]

            arm_stream = sub_p.groupby(["dataset", "channel"], as_index=True).mean(numeric_only=True)
            base_stream = base_p.groupby(["dataset", "channel"], as_index=True).mean(numeric_only=True).reindex(arm_stream.index)

            rec: dict[str, Any] = {
                "n_streams": int(len(arm_stream)),
                "n_pairs": int(len(shared_keys)),
                "means": {m: float(arm_stream[m].mean()) for m in metrics if m in arm_stream.columns},
                "paired_vs_base": {},
            }
            if arm != "Base_SingleCtx":
                for m in metrics:
                    if m in arm_stream.columns and m in base_stream.columns:
                        d = (arm_stream[m] - base_stream[m]).dropna().to_numpy(dtype=np.float64)
                        rec["paired_vs_base"][m] = {
                            "delta": float(d.mean()) if d.size else float("nan"),
                            "ci95": _boot_ci_10k(d),
                            "p_wilcoxon": _wilcoxon_p(d),
                        }
            scorer_out[arm] = rec
        out[scorer] = scorer_out
    return out


def _evaluate_gate(paired: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    for arm in ALL_ARMS:
        if arm == "Base_SingleCtx":
            continue
        passed_any = False
        reasons: list[str] = []
        rel_score = -1e9
        for scorer in ("128Dial_RelTrans", "ZCA_Softmax"):
            rec = paired.get(scorer, {}).get(arm)
            if not rec:
                continue
            pv = rec["paired_vs_base"]
            dpauc = pv.get("pauc_er_05", {}).get("delta", float("nan"))
            dpr = pv.get("pr_auc", {}).get("delta", float("nan"))
            der = pv.get("er_excess_perm", {}).get("delta", float("nan"))
            dfpr = pv.get("test_fpr", {}).get("delta", float("nan"))
            dlate = pv.get("late_step_rec_sust", {}).get("delta", float("nan"))

            no_contam = (not np.isfinite(dlate)) or (dlate >= -0.02)
            cond = (
                (np.isfinite(dpauc) and dpauc >= 0.005)
                or (np.isfinite(dpr) and dpr >= 0.005)
                or (np.isfinite(der) and der >= 0.005 and (not np.isfinite(dfpr) or dfpr <= 0.005))
            )
            if cond and no_contam:
                passed_any = True
                reasons.append(f"{scorer}: dpAUC05={dpauc:+.4f}, dPR={dpr:+.4f}, dExER={der:+.4f}, dLate={dlate:+.4f}")
            if scorer == "128Dial_RelTrans" and np.isfinite(dpauc) and np.isfinite(der):
                rel_score = float(dpauc + der)
        if passed_any:
            candidates.append({"arm": arm, "rel_score": rel_score, "reasons": reasons})
    candidates.sort(key=lambda x: x["rel_score"], reverse=True)
    return (candidates[0]["arm"] if candidates else None), candidates


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("dev19", "archive118"), required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "mh_ctx_ablation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    df_all = _load_shards(f"{args.stage}_shard*.csv", out_dir)
    df_perm = _load_shards(f"{args.stage}_perm_shard*.csv", out_dir)
    df_diag = _load_shards(f"{args.stage}_diag_shard*.csv", out_dir)
    if df_all.empty:
        raise SystemExit(f"No shard CSV files found for stage={args.stage} in {out_dir}")

    df_cal = df_all[df_all["rule"] == "cal0.005"].copy()
    df_p01 = df_all[df_all["rule"] == "posthoc_f01"].copy()
    df_p05 = df_all[df_all["rule"] == "posthoc_f05"].copy()
    paired = _paired_summary(df_cal, df_p01, df_p05)

    perm_summary: dict[str, Any] = {}
    if not df_perm.empty:
        for scorer in ("128Dial_RelTrans", "ZCA_Softmax"):
            ps = df_perm[df_perm["scorer"] == scorer]
            if ps.empty:
                continue
            perm_summary[scorer] = {}
            for arm in ALL_ARMS:
                sub = ps[ps["arm"] == arm]
                if sub.empty:
                    continue
                g = sub.groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
                ch = float(g["chron_hfpr"].mean())
                pm = float(g["perm_hfpr"].mean())
                perm_summary[scorer][arm] = {
                    "n_streams": int(len(g)),
                    "chron_hfpr": ch,
                    "perm_hfpr": pm,
                    "drift_share": float((ch - pm) / ch) if ch > 1e-12 else float("nan"),
                }

    diag_summary: dict[str, Any] = {}
    if not df_diag.empty:
        for arm in ALL_ARMS:
            sub = df_diag[df_diag["arm"] == arm]
            if sub.empty:
                continue
            g = sub.groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
            tel_cols = [c for c in g.columns if c.startswith("gate_") or c.startswith("attn_")]
            diag_summary[arm] = {
                "n_streams": int(len(g)),
                "val_metric": float(g["val_metric"].mean()),
                "train_sec": float(g["train_sec"].mean()),
                "infer_ms_1k": float(g["infer_ms_1k"].mean()),
                "params_train": float(g["params_train"].mean()),
                "telemetry": {c: float(g[c].dropna().mean()) for c in tel_cols if g[c].notna().any()},
            }

    winner, passing = _evaluate_gate(paired)
    summary = {
        "stage": args.stage,
        "paired_metrics": paired,
        "block_permutation": perm_summary,
        "diagnostics": diag_summary,
        "promotion_gate": {"winner": winner, "passing_candidates": passing},
    }
    atomic_write_json(summary, out_dir / f"{args.stage}_summary.json")

    for scorer in ("128Dial_RelTrans", "ZCA_Softmax"):
        print(f"\n=== [{args.stage.upper()}] {scorer} ===")
        for arm, rec in paired.get(scorer, {}).items():
            m = rec["means"]
            pv = rec["paired_vs_base"]
            dp = pv.get("pauc_er_05", {}).get("delta", float("nan"))
            pp = pv.get("pauc_er_05", {}).get("p_wilcoxon", float("nan"))
            de = pv.get("er_excess_perm", {}).get("delta", float("nan"))
            pe = pv.get("er_excess_perm", {}).get("p_wilcoxon", float("nan"))
            print(
                f"  {arm:24s} n={rec['n_streams']:3d} pAUC5={m['pauc_er_05']:.4f} ({dp:+.4f}, p={pp:.3g}) "
                f"PR={m['pr_auc']:.4f} ER={m['event_recall']:.4f} ExER={m['er_excess_perm']:+.4f} ({de:+.4f}, p={pe:.3g}) "
                f"FPR={m['test_fpr']:.4f} LateSust={m.get('late_step_rec_sust', float('nan')):.4f}"
            )

    if args.stage == "dev19":
        if winner is not None:
            print(f"\nPROMOTE_TO_ARCHIVE118: {winner}", flush=True)
        else:
            print("\nSTOP_AT_DEV19: no clear winner", flush=True)


if __name__ == "__main__":
    main()
