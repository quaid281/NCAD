"""Dev-19 selection runners: equal damping budgets, frozen choices, and fail-closed guards."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

import src.models  # noqa: F401  (import before scripts.* to avoid circular imports)
from scripts import run_ca_neural_btsp_benchmark as ca_bench
from scripts import run_quotient_ridge_tuning as ridge
from scripts._quotient_rev3_helpers import fit_scale_norm_resolvent


def test_ridge_mode_uses_ridge_gains_at_the_same_damping() -> None:
    z = torch.randn(400, 5, generator=torch.Generator().manual_seed(42)) * torch.tensor([1.0, 0.5, 0.2, 0.05, 0.01])
    res, d_res = fit_scale_norm_resolvent(z, mode="scale_norm", u_or_alpha=0.1)
    rid, d_rid = fit_scale_norm_resolvent(z, mode="ridge:scale_norm", u_or_alpha=0.1)
    lam, u = np.asarray(rid.evals_desc_), d_rid["reg_u_eff"]
    assert u == d_res["reg_u_eff"] == pytest.approx(0.1 * lam.mean())
    np.testing.assert_allclose(rid.weights_desc_, 1.0 / (lam + u), rtol=1e-9)
    np.testing.assert_allclose(res.weights_desc_, lam / (lam + u) ** 2, rtol=1e-9)


def _toy_stream(ds: str, ch: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(len(ds) + int(ch))
    x = np.sin(np.arange(3200)[:, None] / np.array([5.0, 9.0, 14.0])) + 0.2 * rng.normal(size=(3200, 3))
    y = np.zeros(800, dtype=int)
    y[500:540] = 1
    x[2400 + 500 : 2400 + 540, 1] += 3.0
    return x[:2400].astype(np.float32), x[2400:].astype(np.float32), y


def test_ridge_tuning_freezes_on_dev19_before_evaluation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ridge, "REPORTS", tmp_path)
    monkeypatch.setattr(ridge.rev3, "SUITE_N", {"dev19": 2, "archive118": 2})
    monkeypatch.setattr(ridge.rev3, "_discover_suite_streams", lambda suite: [("toyA", "1"), ("toyBB", "2")])
    monkeypatch.setattr(ridge.rev3, "load_stream", _toy_stream)
    with pytest.raises(FileNotFoundError):
        ridge.main(["--phase", "archive118", "--seeds", "42"])
    ridge.main(["--phase", "dev19", "--seeds", "42"])
    sel = json.loads((tmp_path / "quotient_ridge_tuning_dev19.json").read_text())
    for op, alpha in sel["alpha_star"].items():
        cands = [c for c in sel["sweep"] if c["operator"] == op]
        assert len(cands) == 7
        assert next(c for c in cands if c["alpha"] == alpha)["pauc_er_05"] == max(c["pauc_er_05"] for c in cands)

    ridge.main(["--phase", "archive118", "--seeds", "42"])
    res = json.loads((tmp_path / "quotient_ridge_tuning_archive118.json").read_text())
    assert res["selection"]["alpha_star"] == sel["alpha_star"]
    assert {r["model"] for r in res["rules"]["cal0.005"]["overall"]} == {"Resolvent_Fixed", "Ridge_Fixed", "Resolvent_Tuned", "Ridge_Tuned"}

    partial = ridge._read_csv(tmp_path / "quotient_ridge_tuning_dev19.csv").query("dataset == 'toyA'")
    with pytest.raises(RuntimeError, match="incomplete"):
        ridge.select_alphas(partial)


def test_gain_floor_is_selected_on_dev19_and_enforced_elsewhere(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ca_bench, "ROOT", tmp_path)
    monkeypatch.setattr(ca_bench, "GAIN_FLOOR_JSON", tmp_path / "frozen.json")
    monkeypatch.setattr(ca_bench, "_resolve_suite", lambda suite: [("a", "1"), ("b", "2")])
    (tmp_path / "reports").mkdir()

    def write(floor: float, pauc: float, fpr: float, streams: tuple[str, ...] = ("a:1", "b:2")) -> None:
        rows = [{"stream": s, "arm": "CA_NeuralBTSP_V2", "exact_pauc_05": pauc, "test_fpr": fpr, "hold_fpr": 0.0, "event_recall": 1.0} for s in streams]
        pd.DataFrame(rows).to_csv(tmp_path / f"{ca_bench._default_prefix('dev19', floor)}_real.csv", index=False)

    write(0.0, 0.70, 0.01)
    write(0.25, 0.80, 0.03)
    write(0.5, 0.80, 0.02)
    write(1.0, 0.95, 0.02, streams=("a:1",))
    with pytest.raises(SystemExit, match="frozen value"):
        ca_bench._check_gain_floor_is_frozen("archive118", 0.5)
    with pytest.raises(RuntimeError, match="covers 1 of 2"):
        ca_bench.select_gain_floor([0.0, 1.0])
    assert ca_bench.select_gain_floor([0.5, 0.0, 0.25])["gain_floor"] == 0.5
    ca_bench._check_gain_floor_is_frozen("archive118", 0.5)
    ca_bench._check_gain_floor_is_frozen("archive118", 0.0)
    with pytest.raises(SystemExit):
        ca_bench._check_gain_floor_is_frozen("archive118", 0.25)
