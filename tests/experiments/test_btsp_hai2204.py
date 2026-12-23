"""Focused unit tests for Experiment #9 (frozen-config HAI 22.04 evaluation)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_btsp_hai2204_eval import (
    FROZEN_CFG_PATH,
    build_hai_5block_split,
    run_hai_evaluation,
)


def _write_synthetic_hai_dir(root: Path, k_ch: int = 8, n_const: int = 2) -> Path:
    rng = np.random.default_rng(7)
    cols = [f"P1_S{i:02d}" for i in range(k_ch)]
    t0 = pd.date_range("2021-07-10", periods=400, freq="s")

    def _make_df(n: int, attack_spans: list[tuple[int, int]]) -> pd.DataFrame:
        z = rng.normal(0.0, 1.0, size=(n, k_ch)).astype(np.float32)
        z[:, 1] = 0.8 * z[:, 0] + 0.15 * rng.normal(size=n)
        for c in range(k_ch - n_const, k_ch):
            z[:, c] = 3.5
        y = np.zeros(n, dtype=np.int8)
        for s, e in attack_spans:
            y[s:e] = 1
            z[s:e, 0] += 6.0
        df = pd.DataFrame(z, columns=cols)
        df.insert(0, "timestamp", [str(ts) for ts in t0[:n]])
        df["Attack"] = y
        return df

    for i in range(1, 7):
        _make_df(160, []).to_csv(root / f"train{i}.csv", index=False)
    for i, spans in enumerate([[(60, 75)], [(50, 65), (100, 115)], [(70, 90)], [(55, 70), (110, 125)]], start=1):
        _make_df(160, spans).to_csv(root / f"test{i}.csv", index=False)
    return root


def test_hai_frozen_config_exists_and_excludes_haiend():
    cfg = json.loads(FROZEN_CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["frozen_before_data_extraction"] is True
    assert cfg["dataset"]["n_channels"] == 86
    assert cfg["dataset"]["n_test_files"] == 4
    assert cfg["dataset"]["expected_total_attacks"] == 58
    assert cfg["dataset"]["independent_testbeds_G"] == 1
    assert "HAIEnd 23.05" in cfg["dataset"]["excluded_same_testbed"]
    assert float(cfg["model_defaults"]["gain_floor"]) == 0.0


def test_hai_5block_split_and_end_to_end_eval(tmp_path: Path):
    data_dir = _write_synthetic_hai_dir(tmp_path, k_ch=8, n_const=2)
    cfg = json.loads(FROZEN_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_5block_split(data_dir, cfg, win_c=16, win_s=8, max_tail=48)
    assert split["k_channels"] == 8
    assert split["n_const_train_channels"] == 2
    assert split["total_test_attacks"] == 6
    assert len(split["tests"]) == 4

    out_csv = tmp_path / "hai_eval.csv"
    out_json = tmp_path / "hai_eval.json"
    df = run_hai_evaluation(
        data_dir,
        cfg,
        out_csv,
        out_json,
        win_c=16,
        win_s=8,
        p1_epochs=2,
        p2_epochs=2,
        seeds=[42],
        arms=["CA_NeuralBTSP_V2", "CA_NeuralBTSP_V2_NoPlast", "OnlineLOO_NLMS"],
        max_tail=48,
        resume=False,
    )
    assert out_csv.exists() and out_json.exists()
    # 3 arms x (4 per_file + 1 pooled_58) = 15 rows
    assert len(df) == 15
    pooled = df[df["scope"] == "pooled_58"]
    assert set(pooled["arm"]) == {"CA_NeuralBTSP_V2", "CA_NeuralBTSP_V2_NoPlast", "OnlineLOO_NLMS"}
    assert (pooled["n_events"] == 6).all()
    assert (pooled["exact_pauc_05"] > 0.7).all()
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["k_channels"] == 8 and summary["n_const_train_channels"] == 2
