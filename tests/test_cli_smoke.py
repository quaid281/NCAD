"""Smoke tests for the CLI argument parser and QuotientZCA CLI end-to-end execution.

Verifies that ``python train.py --help`` works, documented commands parse, and
``--model-type quotient_zca`` runs end-to-end with save/load parity.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.cli import main as cli_main, parse_args

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = ROOT / "train.py"


def _run_cli(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TRAIN_PY), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_train_help_exits_zero():
    """``python train.py --help`` must succeed and mention core options."""
    result = _run_cli("--help")
    assert result.returncode == 0, result.stderr
    assert "--encoder" in result.stdout
    assert "--model-type" in result.stdout
    assert "--patch-size" in result.stdout
    assert "quotient_zca" in result.stdout


def test_list_channels_runs():
    """``--list-channels`` should fail cleanly without data, not crash on import."""
    result = _run_cli("--list-channels", timeout=60.0)
    if "Traceback" in result.stderr:
        assert "FileNotFoundError" in result.stderr, result.stderr


def test_unknown_encoder_rejected():
    result = _run_cli("--channel", "A-1", "--encoder", "bogus")
    assert result.returncode != 0


def test_unknown_model_type_rejected():
    result = _run_cli("--channel", "A-1", "--model-type", "bogus")
    assert result.returncode != 0


def test_documented_readme_commands_parse():
    """The documented quick-start and quotient_zca commands must parse cleanly."""
    a1 = parse_args(["--channel", "A-1", "--encoder", "hybrid_tcn", "--epochs", "15"])
    assert a1.channel == "A-1" and a1.epochs == 15
    a2 = parse_args(["--channel", "A-1", "--model-type", "patch_ts_jepa", "--patch-size", "16", "--encoder", "hybrid_tcn"])
    assert a2.model_type == "patch_ts_jepa" and a2.patch_size == 16
    a3 = parse_args([
        "--channel", "S1", "--model-type", "quotient_zca", "--win-len", "32", "--epochs", "0",
        "--quotient-precision", "ridge", "--quotient-pool", "no_tail_tv",
        "--quotient-const-check", "--quotient-per-sensor", "--quotient-nan-policy", "alarm",
    ])
    assert a3.model_type == "quotient_zca" and a3.win_len == 32 and a3.quotient_precision == "ridge"
    assert a3.quotient_pool == "no_tail_tv" and a3.quotient_const_check and a3.quotient_per_sensor


def test_quotient_zca_cli_end_to_end_save_and_load(tmp_path: Path):
    """Run QuotientZCA through src.cli on synthetic float64 telemetry with save/load roundtrip."""
    raw_train = tmp_path / "data" / "raw" / "train"
    raw_test = tmp_path / "data" / "raw" / "test"
    raw_train.mkdir(parents=True)
    raw_test.mkdir(parents=True)

    rng = np.random.default_rng(7)
    t = np.arange(160, dtype=np.float64)[:, None]
    tr = np.sin(t / np.array([[7.0, 11.0, 17.0, 23.0]])) + 0.1 * rng.normal(size=(160, 4)) + 1e7
    te = np.sin(t[:100] / np.array([[7.0, 11.0, 17.0, 23.0]])) + 0.1 * rng.normal(size=(100, 4)) + 1e7
    te[60:70, 0] += 10.0  # clear anomaly
    np.save(raw_train / "S1.npy", tr)
    np.save(raw_test / "S1.npy", te)

    out1 = tmp_path / "run1"
    ckpt = tmp_path / "saved_qz.pt"
    cli_main([
        "--model-type", "quotient_zca",
        "--data-dir", str(tmp_path / "data"),
        "--channel", "S1",
        "--win-len", "32",
        "--epochs", "1",
        "--device", "cpu",
        "--output-dir", str(out1),
        "--save-model", str(ckpt),
    ])
    assert ckpt.exists()
    assert (out1 / "summary.csv").exists()
    metrics1 = json.loads((out1 / "S1" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics1["model_type"] == "quotient_zca" and metrics1["win_len"] == 32
    assert metrics1["alarm_rate"] > 0.0

    # Reload saved checkpoint via --load-model and verify identical window scores.
    out2 = tmp_path / "run2"
    cli_main([
        "--model-type", "quotient_zca",
        "--data-dir", str(tmp_path / "data"),
        "--channel", "S1",
        "--win-len", "32",
        "--device", "cpu",
        "--output-dir", str(out2),
        "--load-model", str(ckpt),
    ])
    p1 = (out1 / "S1" / "window_predictions.csv").read_text(encoding="utf-8")
    p2 = (out2 / "S1" / "window_predictions.csv").read_text(encoding="utf-8")
    assert p1 == p2
