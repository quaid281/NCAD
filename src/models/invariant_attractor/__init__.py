"""Invariant Attractor package: permanent non-Context->Target memory of normal telemetry.

Exposes three parsimonious, strictly causal, Galilean-aware mechanisms and a mandatory
quadratic Gaussian control with zero ``src.scoring`` dependencies:
  - Gem 1: ``QuotientScoreAttractor`` & ``QuotientGaussianControl``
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
    QuotientGaussianControl,
    QuotientMultiscaleEncoder,
    QuotientScoreAttractor,
    galilean_window_center,
    vicreg_var_cov_loss,
)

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
    "QuotientGaussianControl",
    "QuotientMultiscaleEncoder",
    "QuotientScoreAttractor",
    "TwoTimescaleInvariantFusion",
    "galilean_window_center",
    "local_galilean_multilag_residual",
    "vicreg_var_cov_loss",
]
