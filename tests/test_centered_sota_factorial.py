"""Fast CPU unit tests for leak-free Centered-TimesNet & Centered-CATCH factorial wrapper."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_loader import DataLoader
from src.models.baselines import CATCH, TimesNet
from scripts.run_centered_sota_factorial import (
    CenteredWindowWrapper,
    _compute_contrasts,
    build_centered_sota,
    causal_window_center_f64,
    train_centered_sota,
)
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json


def _small_wrapper(kind: str, k_ch: int = 4, seq_len: int = 48, center: bool = True) -> CenteredWindowWrapper:
    torch.manual_seed(42)
    if kind == "catch":
        backbone: torch.nn.Module = CATCH(
            c_in=k_ch, seq_len=seq_len, patch_size=8, d_model=16, n_heads=2, e_layers=1, d_ff=32, dropout=0.0,
        )
    else:
        backbone = TimesNet(c_in=k_ch, d_model=16, d_ff=32, e_layers=1, dropout=0.0, per_sample_fft=True)
    return CenteredWindowWrapper(backbone, kind=kind, center=center).eval()


def test_causal_window_center_f64_exactness_and_validation() -> None:
    rng = np.random.default_rng(42)
    x64 = torch.from_numpy(rng.standard_normal((6, 64, 5)).astype(np.float64))
    offset = torch.from_numpy((15.0 * rng.uniform(0.5, 2.0, size=(1, 1, 5))).astype(np.float64))

    c0 = causal_window_center_f64(x64)
    c1 = causal_window_center_f64(x64 + offset)
    assert c0.dtype == torch.float64
    assert float(c0.mean(dim=1).abs().max().item()) < 1e-14
    assert float((c0 - c1).abs().max().item()) < 1e-13

    with pytest.raises(ValueError):
        causal_window_center_f64(torch.zeros((4, 5)))
    with pytest.raises(ValueError):
        causal_window_center_f64(torch.zeros((4, 0, 5)))


@pytest.mark.parametrize("kind", ("catch", "timesnet"))
def test_wrapper_zero_param_overhead_and_shift15_invariance(kind: str) -> None:
    rng = np.random.default_rng(42)
    seq_len, ctx_len, k_ch = 48, 32, 4
    w_cen = _small_wrapper(kind, k_ch=k_ch, seq_len=seq_len, center=True)
    w_unc = _small_wrapper(kind, k_ch=k_ch, seq_len=seq_len, center=False)
    assert sum(p.numel() for p in w_cen.parameters()) == sum(p.numel() for p in w_unc.parameters())

    x_base = torch.from_numpy(rng.standard_normal((8, seq_len, k_ch)).astype(np.float32))
    offset = torch.from_numpy((15.0 * rng.uniform(0.5, 2.0, size=(1, 1, k_ch))).astype(np.float32))

    s0 = w_cen.score_batch(x_base, context_len=ctx_len)
    s1 = w_cen.score_batch(x_base + offset, context_len=ctx_len)
    assert s0.shape == (8,) and torch.all(torch.isfinite(s0))
    rel_diff = float(((s0 - s1).abs() / torch.clamp(s0.abs(), min=1.0)).max().item())
    assert rel_diff < 1e-5, f"{kind} +15sigma rel_diff={rel_diff:.3e}"

    # Verify training loss is also invariant to +15 sigma offset
    l0 = float(w_cen.compute_loss(x_base).item())
    l1 = float(w_cen.compute_loss(x_base + offset).item())
    assert abs(l0 - l1) / max(1.0, abs(l0)) < 1e-5

    # Contrast: uncentered model MUST react to +15 sigma offset
    u0 = w_unc.score_batch(x_base, context_len=ctx_len)
    u1 = w_unc.score_batch(x_base + offset, context_len=ctx_len)
    assert float((u0 - u1).abs().max().item()) > 1.0


@pytest.mark.parametrize("kind", ("catch", "timesnet"))
def test_strict_causality_and_batch1_streaming_parity(kind: str) -> None:
    rng = np.random.default_rng(42)
    seq_len, ctx_len, k_ch = 48, 32, 4
    model = _small_wrapper(kind, k_ch=k_ch, seq_len=seq_len, center=True)

    stream = rng.standard_normal((96, k_ch)).astype(np.float32)
    wins = torch.from_numpy(DataLoader.create_windows(stream, seq_len, step=1, copy=True))
    s_batch = model.score_batch(wins, context_len=ctx_len).numpy()
    s_b1 = np.array([float(model.score_batch(wins[i : i + 1], context_len=ctx_len).item()) for i in range(len(wins))], dtype=np.float32)
    assert float(np.max(np.abs(s_batch - s_b1))) < 1e-5, f"{kind} batched vs B=1 mismatch"

    # Perturbing strictly future timestamps (> tc) must not perturb any score at <= tc
    tc = 70
    stream_fut = stream.copy()
    stream_fut[tc + 1 :] += 50.0
    wins_fut = torch.from_numpy(DataLoader.create_windows(stream_fut, seq_len, step=1, copy=True))
    s_fut = model.score_batch(wins_fut, context_len=ctx_len).numpy()
    n_past = tc - seq_len + 2
    assert float(np.max(np.abs(s_batch[:n_past] - s_fut[:n_past]))) < 1e-6
    assert float(np.max(np.abs(s_batch[n_past:] - s_fut[n_past:]))) > 1e-2


def test_build_and_train_frozen_hyperparams_cpu_smoke() -> None:
    cpu = torch.device("cpu")
    rng = np.random.default_rng(42)
    tr_w = rng.standard_normal((16, 48, 3)).astype(np.float32)
    val_w = rng.standard_normal((8, 48, 3)).astype(np.float32)
    for kind in ("catch", "timesnet"):
        m_full = build_centered_sota(kind, k_ch=3, device=cpu, center=True, seq_len=48)
        assert m_full.center is True
        m_tr = train_centered_sota(kind, tr_w, val_w, k_ch=3, seed=42, device=cpu, center=True, epochs_override=1)
        out = m_tr.score_batch(torch.from_numpy(val_w), context_len=32)
        assert out.shape == (8,) and torch.all(torch.isfinite(out))


def test_atomic_io_and_paired_contrasts_floor(tmp_path: Path) -> None:
    csv_p = tmp_path / "out.csv"
    json_p = tmp_path / "out.json"
    df_in = pd.DataFrame([{"dataset": "D0", "channel": "c0", "val": 1.5}])
    atomic_write_csv(df_in, csv_p)
    atomic_write_json({"ok": True, "n": 3}, json_p)
    assert len(pd.read_csv(csv_p)) == 1
    assert json.loads(json_p.read_text(encoding="utf-8"))["n"] == 3

    # Build synthetic 3-dataset stream-level table (G=3 -> exact sign-flip floor 2 / 2^3 = 0.25)
    recs = []
    for g in range(3):
        for i in range(4):
            s = f"D{g}:s{i}"
            base_v = 0.8 + 0.01 * i
            for mod, delta in (("Galilean_LJEPA_Base_ZCA", 0.0), ("Centered_CATCH", -0.25), ("CATCH", -0.30)):
                recs.append({
                    "dataset": f"D{g}", "stream": s, "model": mod,
                    "pauc_er_05": base_v + delta, "pauc_er_01": base_v + delta, "pr_auc": 0.3 + delta * 0.2,
                    "event_recall": 0.7 + delta, "er_excess_perm": 0.2 + delta * 0.5,
                    "f1": 0.2 + delta * 0.2, "hold_fpr": 0.01, "test_fpr": 0.02 - delta * 0.1,
                })
    s_avg = pd.DataFrame(recs)
    rows = _compute_contrasts(
        s_avg,
        {"Galilean_LJEPA_Base_ZCA": ["Centered_CATCH", "CATCH"]},
        ["Galilean_LJEPA_Base_ZCA", "Centered_CATCH", "CATCH"],
    )
    pa5 = [r for r in rows if r["comparator"] == "Centered_CATCH" and r["metric"] == "pauc_er_05"][0]
    assert abs(pa5["diff_mean"] - 0.25) < 1e-9
    assert abs(pa5["p_cluster"] - 0.25) < 1e-9
    assert pa5["p_holm_sota_family"] >= pa5["p_wilcoxon"]
    assert pa5["ci95_low"] > 0.20 and pa5["ci95_high"] <= 0.26
