"""Invariant Attractor package: permanent non-Context->Target memory of normal telemetry.

Exposes the Quotient-ZCA flagship and three strictly causal, Galilean-aware mechanisms with
zero ``src.scoring`` dependencies:
  - Flagship: ``QuotientZCA`` (encoder + closed-form ``QuotientGaussianControl`` head)
  - Gem 1: ``QuotientScoreAttractor`` (Quotient-DSM)
  - Gem 2: ``GaugeSubspaceLevel``
  - Gem 3: ``TwoTimescaleInvariantFusion`` & ``local_galilean_multilag_residual``
"""

from __future__ import annotations

from src.models.invariant_attractor.gauge_subspace import (
    DEFAULT_MAX_RANK_FRAC,
    DEFAULT_VAR_THRESHOLD,
    GaugeSubspaceLevel,
    TwoTimescaleInvariantFusion,
    local_galilean_multilag_residual,
)
from src.models.invariant_attractor.quotient_score import (
    CausalDilatedDSBlock,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_LATENT_DIM,
    DEFAULT_SCORE_HIDDEN,
    DEFAULT_SIGMA_MAX,
    DEFAULT_SIGMA_MIN,
    DEFAULT_WIN_LEN,
    DenoisingScoreMLP,
    POOL_MODES,
    QuotientGaussianControl,
    QuotientMultiscaleEncoder,
    QuotientScoreAttractor,
    galilean_window_center,
    vicreg_var_cov_loss,
)
from src.models.invariant_attractor.quotient_zca import QuotientZCA

__all__ = [
    "CausalDilatedDSBlock",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_LATENT_DIM",
    "DEFAULT_MAX_RANK_FRAC",
    "DEFAULT_SCORE_HIDDEN",
    "DEFAULT_SIGMA_MAX",
    "DEFAULT_SIGMA_MIN",
    "DEFAULT_VAR_THRESHOLD",
    "DEFAULT_WIN_LEN",
    "DenoisingScoreMLP",
    "GaugeSubspaceLevel",
    "POOL_MODES",
    "QuotientGaussianControl",
    "QuotientMultiscaleEncoder",
    "QuotientScoreAttractor",
    "QuotientZCA",
    "TwoTimescaleInvariantFusion",
    "galilean_window_center",
    "local_galilean_multilag_residual",
    "vicreg_var_cov_loss",
]
