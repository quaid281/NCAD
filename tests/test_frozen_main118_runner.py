"""CPU-only unit tests for Stage 2 frozen config lock and Main-118 / HAI test2..4 runner.

Verifies (strictly CPU-only, zero evaluation of Main-118, HAI test2..4, or Holdout-131):
  1. SHA-256 freeze lock succeeds on unmodified frozen sources and fails closed on tampering.
  2. Exact stream/file counts: 118 Main-118 streams (16 K<=10, 71 11<=K<=35, 31 K>=36) + 3 HAI test2..4 files (51 attacks).
  3. Holdout-131 (Prospective-131: MITDB, SVDB, cicids), Dev-19, GHL, and HAI test1.csv hard-rejection.
  4. Resume checkpoint deduplication & partial-pair cleanup for both Main-118 and HAI test2..4.
  5. Stream-first seed-averaging before paired Wilcoxon + 95% bootstrap CIs and width stratification.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.models  # noqa: F401
from src.models.incompressible_flow import IncompQuantileMHSuite

from scripts.run_incomp_quantile_mh_main118 import (
    DEFAULT_CONFIG,
    ROOT,
    assert_no_holdout_leakage,
    dedupe_rows,
    load_and_verify_config,
    load_hai234_resume_state,
    load_holdout131_streams,
    load_main118_resume_state,
    load_main118_streams,
    summarize_main118,
    verify_hai234_config,
)


def test_sha256_freeze_lock_and_tamper_rejection(tmp_path: Path) -> None:
    cfg = load_and_verify_config(DEFAULT_CONFIG)
    assert tuple(cfg["arm_names"]) == IncompQuantileMHSuite.ARM_NAMES
    assert cfg["model_hyperparameters"]["horizons"] == [1, 8, 64]
    assert cfg["model_hyperparameters"]["fluid_win"] == 32
    assert cfg["model_hyperparameters"]["center_win"] == 64
    assert cfg["model_hyperparameters"]["epochs"] == 20
    assert len(cfg["source_sha256"]) == 3

    # Tampered hash in config must fail closed
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["source_sha256"]["src/models/incompressible_flow/mh_suite.py"] = "0" * 64
    bad_path = tmp_path / "tampered.json"
    bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_and_verify_config(bad_path)

    # Tampered source file on disk must fail closed against valid config
    fake_root = tmp_path / "repo"
    for rel in cfg["source_sha256"]:
        dst = fake_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())
    assert load_and_verify_config(DEFAULT_CONFIG, root=fake_root)["frozen_before_evaluation"] is True
    (fake_root / "src/models/incompressible_flow/operators.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_and_verify_config(DEFAULT_CONFIG, root=fake_root)


def test_exact_stream_counts_and_holdout131_quarantine() -> None:
    cfg = load_and_verify_config(DEFAULT_CONFIG)
    streams = load_main118_streams(cfg)
    assert len(streams) == 118
    assert len(set(streams)) == 118

    hold131 = load_holdout131_streams(cfg)
    assert len(hold131) == 131
    assert set(f"{d}:{c}" for d, c in streams).isdisjoint(hold131)

    # Verify exact Main-118 width stratification counts (16 + 71 + 31 = 118)
    manifest = pd.read_csv(ROOT / cfg["cohorts"]["main118"]["manifest_csv"])
    arch = manifest[manifest["cohort"] == "Archive-118"]
    assert int((arch["k_channels"] <= 10).sum()) == 16
    assert int(((arch["k_channels"] >= 11) & (arch["k_channels"] <= 35)).sum()) == 71
    assert int((arch["k_channels"] >= 36).sum()) == 31

    # Hard-reject Holdout-131, Dev-19, and GHL streams
    for bad in ([("MITDB", "100")], [("SVDB", "800")], [("cicids", "0")], [("Daphnet", "S01R01E1")], [("GHL", "17_Lev")]):
        with pytest.raises(ValueError, match="QUARANTINE VIOLATION"):
            assert_no_holdout_leakage(bad, cfg)

    # Verify HAI test2..4 exact 3 files, 51 attacks, zero test1.csv, and valid official 86 tag names
    hai_files = verify_hai234_config(cfg)
    assert hai_files == ["test2.csv", "test3.csv", "test4.csv"]
    bad_hai = copy.deepcopy(cfg)
    bad_hai["cohorts"]["hai234"]["test_files"] = ["test1.csv", "test2.csv", "test3.csv"]
    with pytest.raises(ValueError, match="Invalid HAI test2..4"):
        verify_hai234_config(bad_hai)

    train1_cols = set(pd.read_csv(ROOT / cfg["cohorts"]["hai234"]["data_dir"] / "train1.csv", nrows=1).columns)
    for stem, exp_cnt in (("test2", 17), ("test3", 10), ("test4", 24)):
        entries = cfg["cohorts"]["hai234"]["attack_targets"][stem]
        assert len(entries) == exp_cnt
        for _, cols in entries:
            assert len(cols) >= 1 and set(cols).issubset(train1_cols)


def test_resume_deduplication_and_stream_first_stats(tmp_path: Path) -> None:
    cfg = load_and_verify_config(DEFAULT_CONFIG)
    arms = list(IncompQuantileMHSuite.ARM_NAMES)

    # Build 1 complete (stream, seed) + duplicate + 1 partial (stream, seed) -> partial dropped, dup collapsed
    rows = []
    for sname, ds, k_ch, sd, n_arms in (("SMAP:A-3", "SMAP", 25, 42, 6), ("Daphnet:S05R01E0", "Daphnet", 9, 42, 3)):
        for arm in arms[:n_arms]:
            for rule in ("cal0.005", "SPOT"):
                rows.append({"stream": sname, "dataset": ds, "k_channels": k_ch, "seed": sd, "arm": arm, "rule": rule, "tau": 1.23, "vus_pr": 0.5})
    rows.append(dict(rows[0], vus_pr=0.77))  # Duplicate of first row; last wins
    csv_p = tmp_path / "m118.csv"
    pd.DataFrame(rows).to_csv(csv_p, index=False)

    clean, done = load_main118_resume_state(csv_p)
    assert done == {("SMAP:A-3", 42)}
    assert len(clean) == 12
    assert clean[0]["vus_pr"] == pytest.approx(0.77)
    assert len(dedupe_rows(rows, ("stream", "seed", "arm", "rule"))) == 18

    # HAI resume requires BOTH 48 result rows and 255 loc rows per seed
    res_p, loc_p = tmp_path / "hai_res.csv", tmp_path / "hai_loc.csv"
    h_res = [
        {"stream": st, "seed": sd, "arm": a, "rule": rl, "tau": 1.0}
        for sd in (42, 123)
        for st in ("HAI_22_04:test2", "HAI_22_04:test3", "HAI_22_04:test4", "HAI_22_04:pooled_51")
        for a in arms for rl in ("cal0.005", "SPOT")
    ]
    h_loc = [
        {"test_file": tf, "attack_id": f"{tf}_{i}", "arm": a, "seed": 42}
        for tf, cnt in (("test2", 17), ("test3", 10), ("test4", 24))
        for i in range(cnt) for a in cfg["per_sensor_arms"]
    ]
    pd.DataFrame(h_res).to_csv(res_p, index=False)
    pd.DataFrame(h_loc).to_csv(loc_p, index=False)
    c_res, c_loc, h_done = load_hai234_resume_state(res_p, loc_p)
    assert h_done == {42} and len(c_res) == 48 and len(c_loc) == 255

    # Verify stream-first seed-averaging before paired Wilcoxon (6 streams x 2 seeds -> paired n_streams == 6, NOT 12)
    synth = []
    for i, (ds, k_ch) in enumerate([("Daphnet", 9), ("GECCO", 9), ("SMAP", 25), ("Exathlon", 20), ("SMD", 38), ("MSL", 55)]):
        for sd in (42, 123):
            for j, arm in enumerate(arms):
                for rule in ("cal0.005", "SPOT"):
                    val = 0.80 - 0.05 * j + 0.01 * i + (0.02 if sd == 42 else -0.02)
                    synth.append({
                        "stream": f"{ds}:s{i}", "dataset": ds, "k_channels": k_ch, "seed": sd, "arm": arm, "rule": rule,
                        "tau": 1.0, "vus_pr": val, "vus_roc": val, "auroc": val, "pr_auc": val, "pA@5": val,
                        "pA@1": val, "exact_pauc_05": val, "event_recall": val, "f1": val,
                        "test_fpr": 0.01, "hold_fpr": 0.005, "n_params": 1000, "fit_sec": 1.0,
                    })
    summ = summarize_main118(pd.DataFrame(synth), cfg, elapsed_sec=1.0)
    assert summ["n_streams"] == 6 and summ["seeds"] == [42, 123]
    p0 = summ["rules"]["cal0.005"]["paired_overall"][0]
    assert p0["n_streams"] == 6 and p0["metrics"]["vus_pr"]["mean_diff"] == pytest.approx(0.05)
    assert summ["rules"]["cal0.005"]["width_strata"]["K<=10"]["n_streams"] == 2
    assert summ["rules"]["cal0.005"]["width_strata"]["11<=K<=35"]["n_streams"] == 2
    assert summ["rules"]["cal0.005"]["width_strata"]["K>=36"]["n_streams"] == 2
