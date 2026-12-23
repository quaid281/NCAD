#!/usr/bin/env python3
"""Tune Ridge and Resolvent damping with equal budgets on Dev-19, then evaluate them frozen.

Both operators share each trained encoder, the same seven-value damping grid, and the same
selection rule (max stream-averaged pA@5, ties within 1e-6 go to the lower tFPR).

    python scripts/run_quotient_ridge_tuning.py --phase dev19
    python scripts/run_quotient_ridge_tuning.py --phase archive118
    python scripts/run_quotient_ridge_tuning.py --phase holdout131
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models before scripts.tnnls_revision to avoid circular imports.
import src.models  # noqa: F401
from scripts import run_quotient_rev3_controls as rev3
from scripts._quotient_rev3_helpers import DEFAULT_U, REPORTS, contrasts_full
from scripts.run_fluid_v2_dev19_bakeoff import _stream_rule_table
from scripts.run_quotient_reviewer_ablations import SUMMARY_COLS, _read_csv, _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_json

OPERATORS: dict[str, str] = {"Resolvent": "", "Ridge": "ridge:"}
SUITES: tuple[str, ...] = ("dev19", "archive118", "holdout131")
ArmSpec = tuple[str, str, str, float]


def fixed_arms() -> list[ArmSpec]:
    return [(f"{op}_Fixed", "QuotSphere", f"{prefix}fixed", DEFAULT_U) for op, prefix in OPERATORS.items()]


def dev19_arms() -> list[ArmSpec]:
    return fixed_arms() + [
        (f"{op}_Alpha_{rev3.ALPHA_LABELS[a]}", "QuotSphere", f"{prefix}scale_norm", a)
        for op, prefix in OPERATORS.items() for a in rev3.ALPHA_GRID
    ]


def tuned_arms(alpha_star: dict[str, float]) -> list[ArmSpec]:
    return fixed_arms() + [
        (f"{op}_Tuned", "QuotSphere", f"{prefix}scale_norm", alpha_star[op]) for op, prefix in OPERATORS.items()
    ]


def select_alphas(df_dev: pd.DataFrame) -> dict[str, Any]:
    """Pick one damping value per operator from the complete Dev-19 sweep."""
    counts = df_dev[df_dev["rule"] == "cal0.005"].groupby("model")["stream"].nunique()
    missing = [a[0] for a in dev19_arms() if counts.get(a[0], 0) != rev3.SUITE_N["dev19"]]
    if missing:
        raise RuntimeError(f"Dev-19 sweep is incomplete; rerun --phase dev19. Missing: {missing}")
    means = _stream_rule_table(df_dev, "cal0.005").groupby("model")[["pauc_er_05", "test_fpr"]].mean()
    alpha_star, sweep = {}, []
    for op in OPERATORS:
        cands = [{"operator": op, "alpha": a, **means.loc[f"{op}_Alpha_{rev3.ALPHA_LABELS[a]}"].to_dict()} for a in rev3.ALPHA_GRID]
        best = max(c["pauc_er_05"] for c in cands)
        alpha_star[op] = min((c for c in cands if best - c["pauc_er_05"] <= 1e-6), key=lambda c: c["test_fpr"])["alpha"]
        sweep.extend(cands)
    edge = [op for op, a in alpha_star.items() if a in (rev3.ALPHA_GRID[0], rev3.ALPHA_GRID[-1])]
    return {"alpha_star": alpha_star, "alpha_grid": list(rev3.ALPHA_GRID), "selected_at_grid_edge": edge, "sweep": sweep}


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    """Mean metrics per arm plus paired contrasts of tuned Ridge against both Resolvent settings."""
    comps = {"Ridge_Tuned": ["Resolvent_Tuned", "Resolvent_Fixed", "Ridge_Fixed"], "Resolvent_Tuned": ["Resolvent_Fixed"]}
    out: dict[str, Any] = {"n_streams": int(df["stream"].nunique()), "rules": {}}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule)
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        out["rules"][rule] = {
            "overall": s_avg.groupby("model", as_index=False)[cols].mean().to_dict("records"),
            "dataset_macro": s_avg.groupby(["model", "dataset"])[cols].mean().groupby("model").mean().reset_index().to_dict("records"),
            "contrasts": contrasts_full(s_avg, list(comps), comps),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=SUITES, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(rev3.SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None, help="Smoke run on the first N streams; writes *_smoke.csv only.")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csvs = {s: REPORTS / f"quotient_ridge_tuning_{s}.csv" for s in SUITES}
    selection = None if args.phase == "dev19" else select_alphas(_read_csv(csvs["dev19"]))
    arms = dev19_arms() if selection is None else tuned_arms(selection["alpha_star"])
    smoke = args.max_streams is not None
    out_csv = csvs[args.phase].with_name(f"{csvs[args.phase].stem}_smoke.csv") if smoke else csvs[args.phase]
    rev3.run_exp_a_suite(args.phase, out_csv, arms, tuple(args.seeds), device, resume=not args.no_resume, max_streams=args.max_streams)
    if smoke:
        print(f"[RIDGE] smoke run only -> {out_csv}", flush=True)
        return

    df = _read_csv(out_csv)
    result = select_alphas(df) if selection is None else {"selection": selection, **summarize(df)}
    out_json = REPORTS / f"quotient_ridge_tuning_{args.phase}.json"
    atomic_write_json(_sanitize_json(result), out_json)
    print(f"[RIDGE] alpha_star={(selection or result)['alpha_star']} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
