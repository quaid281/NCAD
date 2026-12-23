"""Missing readings must neither blank a detector nor stop it from adapting."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models import CellAutonomousNeuralBTSPModel, QuotientZCA, TwoPopNeuralBTSPModel
from src.models._jepa_utils import carry_forward_missing
from src.models.neural_btsp import _phase2_episodes
from src.models.online_adaptive_baselines import OnlineLOO_NLMS

NAN, INF = float("nan"), float("inf")
CPU = torch.device("cpu")


def _series(n: int = 2600, k_ch: int = 4, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    return (np.sin(t / np.array([7.0, 11.0, 16.0, 23.0])[:k_ch]) @ rng.normal(size=(k_ch, k_ch)) + 0.1 * rng.normal(size=(n, k_ch))).astype(np.float32)


def _wins(x: np.ndarray, stride: int = 1, w_len: int = 64) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, w_len, axis=0)[::stride].transpose(0, 2, 1)


def test_carry_forward_missing_semantics() -> None:
    x = torch.tensor([[NAN, 1.0, NAN], [2.0, INF, NAN], [NAN, -INF, NAN], [5.0, 4.0, NAN]])
    causal = torch.tensor([[0.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 1.0, 0.0], [5.0, 4.0, 0.0]])
    assert torch.equal(carry_forward_missing(x, dim=0), causal)
    backfilled = causal.clone()
    backfilled[0, 0] = 2.0
    assert torch.equal(carry_forward_missing(x, dim=0, backfill=True), backfilled)
    assert torch.equal(carry_forward_missing(x[None], dim=-2)[0], causal)
    clean = torch.ones(3, 2)
    assert carry_forward_missing(clean, dim=0) is clean


@pytest.fixture(scope="module")
def fitted() -> dict[str, object]:
    x = _series()
    blocks = _wins(x[:1200], 8), _wins(x[1000:1600]), _wins(x[1500:2000])
    v1 = TwoPopNeuralBTSPModel(4, d_node=8, d_ca3=8)
    v1.fit_two_phase(*blocks, CPU, p1_epochs=2, p2_epochs=2)
    with torch.no_grad():
        v1.raw_eta.fill_(0.2)  # keep the online path active
    ca = CellAutonomousNeuralBTSPModel(4, d_node=8, d_ca3=8)
    ca.fit_two_phase(*blocks, CPU, p2_epochs=2, phase1_source=v1)
    nlms = OnlineLOO_NLMS(4)
    nlms.fit(*blocks)
    return {"v1": v1, "ca": ca, "nlms": nlms}


@pytest.mark.parametrize("name", ["v1", "ca", "nlms"])
@pytest.mark.parametrize("bad", [NAN, INF])
def test_online_models_keep_adapting_after_a_missing_reading(fitted, name: str, bad: float) -> None:
    """Scores must match a run whose gap was filled by hand, including a later sustained shift."""
    x = _series(900, seed=7)
    x[400:, 0] += 4.0
    gap, filled = x.copy(), x.copy()
    gap[200:203, 2], filled[200:203, 2] = bad, x[199, 2]
    model = fitted[name]
    got, info = model.score_block(gap[:, None, :])
    np.testing.assert_array_equal(got, model.score_block(filled[:, None, :])[0])
    np.testing.assert_array_equal(got[:200], model.score_block(x[:, None, :])[0][:200])
    if name != "nlms":
        assert info["missing_rate"] == pytest.approx(3 / x.size)


def test_fitting_rejects_missing_training_readings() -> None:
    x = _series(900)
    x[100, 1] = NAN
    blocks = _wins(x[:600], 8), _wins(x[500:700]), _wins(x[650:850])
    for model, args in ((TwoPopNeuralBTSPModel(4), (*blocks, CPU)), (OnlineLOO_NLMS(4), blocks)):
        with pytest.raises(ValueError, match="NaN or Inf"):
            (model.fit_two_phase if len(args) == 4 else model.fit)(*args)


def test_quotient_zca_still_reads_other_sensors_after_a_missing_reading() -> None:
    x = _series(1600)
    det = QuotientZCA(4).fit(_wins(x[:1000], 2), seed=42, epochs=1)
    w = _wins(x[1000:]).copy()
    gap, filled = w.copy(), w.copy()
    gap[:, 40, 2], filled[:, 40, 2] = NAN, w[:, 39, 2]
    got = det.score_windows(gap)
    np.testing.assert_allclose(got, det.score_windows(filled), rtol=1e-6)
    assert np.std(got) > 0.1 * np.std(det.score_windows(w)) > 0.0
    fault = gap.copy()
    fault[:, -8:, 0] += 8.0
    assert np.median(det.score_windows(fault)) > np.quantile(got, 0.95)


def test_phase2_episodes_keep_single_sensor_samples_consecutive() -> None:
    for k_ch, stride in ((1, 1), (3, 4)):
        model = TwoPopNeuralBTSPModel(k_ch, d_node=8, d_ca3=8)
        model.x_mu_, model.x_sd_ = np.zeros(k_ch, np.float32), np.ones(k_ch, np.float32)
        ramp = np.repeat(np.arange(256, dtype=np.float32)[:, None], k_ch, axis=1)
        y, _, _ = _phase2_episodes(model, ramp, ramp, CPU)
        np.testing.assert_allclose(np.diff(np.sinh(y[0, :8, 0].double().numpy())), stride, rtol=1e-4)
