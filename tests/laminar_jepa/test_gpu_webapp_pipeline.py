"""Verification test for the local GPU Laminar-JEPA (L-JEPA) interactive explorer pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import gpu_pipeline
from app.gpu_pipeline import list_available_streams, run_laminar_jepa_on_gpu


@pytest.fixture(autouse=True)
def _clear_gpu_pipeline_cache():
    """Isolate the module-level result cache across tests."""
    gpu_pipeline._CACHE.clear()
    yield
    gpu_pipeline._CACHE.clear()


def _make_synthetic_stream_df(n_rows: int, seed: int, anomaly_slice: slice | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 20.0 * np.pi, n_rows, dtype=np.float32)
    freqs = np.linspace(1.0, 3.0, 9, dtype=np.float32)
    phases = np.linspace(0.0, 1.5, 9, dtype=np.float32)
    data = np.sin(t[:, None] * freqs[None, :] + phases[None, :]) + 0.05 * rng.standard_normal((n_rows, 9)).astype(
        np.float32
    )
    labels = np.zeros(n_rows, dtype=np.int32)
    if anomaly_slice is not None:
        data[anomaly_slice, :3] += 6.0
        labels[anomaly_slice] = 1

    cols = {f"ch_{i}": data[:, i] for i in range(9)}
    cols["is_anomaly"] = labels
    df = pd.DataFrame(cols)
    df.insert(0, "timestamp", np.arange(n_rows, dtype=np.int64))
    return df


@pytest.fixture
def synthetic_gecco_root(tmp_path: Path) -> Path:
    """Create a self-contained synthetic GECCO stream directory without mTSBench_data."""
    ds_dir = tmp_path / "GECCO"
    ds_dir.mkdir(parents=True, exist_ok=True)
    _make_synthetic_stream_df(1800, seed=42).to_csv(ds_dir / "GECCO_water_quality_train.csv", index=False)
    _make_synthetic_stream_df(460, seed=43, anomaly_slice=slice(370, 410)).to_csv(
        ds_dir / "GECCO_water_quality_test.csv", index=False
    )
    return tmp_path


def test_list_available_streams_discovers_datasets(synthetic_gecco_root: Path, tmp_path: Path):
    catalog = list_available_streams(data_root=synthetic_gecco_root)
    assert "datasets" in catalog
    assert "presets" in catalog
    assert "GECCO" in catalog["datasets"]
    assert "GECCO_water_quality" in catalog["datasets"]["GECCO"]
    assert any(p["dataset"] == "GECCO" and p["stream"] == "GECCO_water_quality" for p in catalog["presets"])

    missing_catalog = list_available_streams(data_root=tmp_path / "missing")
    assert missing_catalog["datasets"] == {}


def test_run_laminar_jepa_on_gpu_gecco_smoke(synthetic_gecco_root: Path):
    payload = run_laminar_jepa_on_gpu(
        dataset="GECCO",
        stream="GECCO_water_quality",
        epochs=2,
        seed=42,
        max_test_steps=460,
        data_root=synthetic_gecco_root,
    )
    meta = payload["meta"]
    assert meta["n_channels"] == 9
    assert meta["n_frames"] > 50
    assert "laminar" in payload["metrics"]
    assert len(payload["latent"]["barycenter_2d"]) == 2
    assert len(payload["latent"]["te_pred_2d"]) == 3
    assert len(payload["latent"]["te_tgt_2d"]) == 3
    assert len(payload["whitening"]["live_zca_2d"]) == meta["n_frames"]
    assert len(payload["dials"]["ratios"][0]) == 128
    assert payload["thresholds"]["k_quorum"] >= 3.5
