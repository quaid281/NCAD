#!/usr/bin/env python3
"""Recompute exact family-matched Holm/BH contrasts and clean table rankings."""
from __future__ import annotations

import json, os
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GT_PATH = ROOT / "reports" / "quotient_memory_ground_truth.json"
OUT_PATH = ROOT / "reports" / "quotient_memory_clean_contrasts.json"
EXCLUDED: Set[str] = {
    "Galilean_LJEPA_Base_ZCA", "Galilean_LJEPA_Untrained_Rand", "FluidFlow_RelTrans",
    "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel", "SpectralNS_ShockOnly", "Centered_ZeroPred",
}
OPS_MODELS: List[str] = [
    "Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Gem1_FrozenEnc",
    "Control_QuotientGaussian_FrozenEnc", "Gem1_Untrained_DSM", "Centered_MultiLagDiff_ZeroPred",
    "Unwhitened_MultiLagDiff_ZeroPred", "Centered_AE", "NCAD", "Centered_TimesNet", "Centered_CATCH",
]


def _holm(pvals: Sequence[float]) -> np.ndarray:
    m, order = len(pvals), np.argsort(pvals, kind="mergesort")
    adj, running = np.empty(m, dtype=np.float64), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * float(pvals[idx]))
        adj[idx] = min(1.0, running)
    return adj


def _bh(pvals: Sequence[float]) -> np.ndarray:
    m, order = len(pvals), np.argsort(pvals, kind="mergesort")
    adj, running = np.empty(m, dtype=np.float64), 1.0
    for rev in range(m - 1, -1, -1):
        idx = order[rev]
        running = min(running, float(pvals[idx]) * m / (rev + 1))
        adj[idx] = min(1.0, running)
    return adj


def _recompute_contrasts(contrasts: Sequence[Dict[str, Any]], kept: Set[str]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in contrasts:
        if row["focal"] in kept and row["comparator"] in kept:
            groups[(row["focal"], row["metric"])].append(dict(row))
    out: List[Dict[str, Any]] = []
    for _, fam in sorted(groups.items()):
        ps = [float(r["p_wilcoxon"]) for r in fam]
        for r, hv, bv in zip(fam, _holm(ps), _bh(ps)):
            r["family_size"], r["p_holm"], r["p_bh"] = len(fam), float(hv), float(bv)
            out.append(r)
    return out


def _by_model(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {r["model"]: r for r in rows}


def _filter_ops(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_m = _by_model(rows)
    return [by_m[m] for m in OPS_MODELS if m in by_m]


def _rank_columns(
    models: Sequence[str], specs: Sequence[Tuple[str, Callable[[str], float], bool, int]]
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for col, getter, hi, dec in specs:
        scored = sorted(((m, float(getter(m))) for m in models), key=lambda t: t[1], reverse=hi)
        top3 = [{"model": m, "value": v, "formatted": f"{v:.{dec}f}"} for m, v in scored[:3]]
        b_f, s_f = top3[0]["formatted"], top3[1]["formatted"]
        ties_b = [m for m, v in scored if f"{v:.{dec}f}" == b_f]
        ties_s = [m for m, v in scored if f"{v:.{dec}f}" == s_f and m not in ties_b]
        out[col] = {"higher_better": hi, "best": top3[0], "second": top3[1],
                    "ties_at_best_display": ties_b, "ties_at_second_display": ties_s, "top3": top3}
    return out


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> int:
    with open(GT_PATH, "r", encoding="utf-8") as f:
        gt = json.load(f)
    ac, hc, hs = gt["archive118"]["rules"]["cal0.005"], gt["holdout131"]["rules"]["cal0.005"], gt["holdout131"]["rules"]["SPOT"]
    arch_kept = [r["model"] for r in ac["overall"] if r["model"] not in EXCLUDED]
    hold_kept = [r["model"] for r in hc["overall"] if r["model"] not in EXCLUDED]
    assert len(arch_kept) == 19 and len(hold_kept) == 14, (len(arch_kept), len(hold_kept))

    ao, am, ax, ag = map(_by_model, (ac["overall"], ac["macro9"], ac["ex_smap"], ac["gecco"]))
    arch_specs = [
        ("pauc_er_05", lambda m: ao[m]["pauc_er_05"], True, 3), ("pauc_er_01", lambda m: ao[m]["pauc_er_01"], True, 3),
        ("pr_auc", lambda m: ao[m]["pr_auc"], True, 3), ("event_recall", lambda m: ao[m]["event_recall"], True, 3),
        ("er_excess_perm", lambda m: ao[m]["er_excess_perm"], True, 3), ("test_fpr_pct", lambda m: 100.0 * ao[m]["test_fpr"], False, 2),
        ("macro9_pauc_er_05", lambda m: am[m]["pauc_er_05"], True, 3), ("ex_smap_pauc_er_05", lambda m: ax[m]["pauc_er_05"], True, 3),
        ("gecco_test_fpr_pct", lambda m: 100.0 * ag[m]["test_fpr"], False, 2),
    ]
    ho, he, hi, hm, hsp = map(_by_model, (hc["overall"], hc["ecg_125"], hc["cicids_6"], hc["macro3"], hs["overall"]))
    hold_specs = [
        ("pauc_er_05", lambda m: ho[m]["pauc_er_05"], True, 3), ("pauc_er_01", lambda m: ho[m]["pauc_er_01"], True, 3),
        ("pr_auc", lambda m: ho[m]["pr_auc"], True, 3), ("event_recall", lambda m: ho[m]["event_recall"], True, 3),
        ("er_excess_perm", lambda m: ho[m]["er_excess_perm"], True, 3), ("test_fpr_pct", lambda m: 100.0 * ho[m]["test_fpr"], False, 2),
        ("ecg_pauc_er_05", lambda m: he[m]["pauc_er_05"], True, 3), ("ecg_test_fpr_pct", lambda m: 100.0 * he[m]["test_fpr"], False, 2),
        ("cicids_pauc_er_05", lambda m: hi[m]["pauc_er_05"], True, 3), ("macro3_pauc_er_05", lambda m: hm[m]["pauc_er_05"], True, 3),
        ("spot_event_recall", lambda m: hsp[m]["event_recall"], True, 3), ("spot_er_excess_perm", lambda m: hsp[m]["er_excess_perm"], True, 3),
        ("spot_test_fpr_pct", lambda m: 100.0 * hsp[m]["test_fpr"], False, 2),
    ]
    payload = {
        "meta": {
            "source": str(GT_PATH.relative_to(ROOT)).replace("\\", "/"), "excluded_models": sorted(EXCLUDED),
            "archive118_n_models": len(arch_kept), "holdout131_n_models": len(hold_kept),
            "archive118_models": arch_kept, "holdout131_models": hold_kept,
            "adjustment_note": "Exact step-down Holm-Bonferroni and step-up BH per (focal, metric) over kept models.",
        },
        "archive118": {
            "table2_rankings": _rank_columns(arch_kept, arch_specs),
            "rules": {r: {"contrasts": _recompute_contrasts(gt["archive118"]["rules"][r]["contrasts"], set(arch_kept))} for r in ("cal0.005", "SPOT")},
        },
        "holdout131": {
            "table3_rankings": _rank_columns(hold_kept, hold_specs),
            "rules": {r: {"contrasts": _recompute_contrasts(gt["holdout131"]["rules"][r]["contrasts"], set(hold_kept))} for r in ("cal0.005", "SPOT")},
        },
        "ops_fpr_quantiles": {
            r: {"archive118": _filter_ops(gt["archive118"]["rules"][r]["ops_fpr_reliability"]),
                "holdout131": _filter_ops(gt["holdout131"]["rules"][r]["ops_fpr_reliability"]),
                "pooled_249": _filter_ops(gt["pooled_249_ops_fpr"][r])}
            for r in ("cal0.005", "SPOT")
        },
    }
    _atomic_write_json(OUT_PATH, payload)
    print(f"Wrote {OUT_PATH} (Arch-118: {len(arch_kept)}, Holdout-131: {len(hold_kept)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
