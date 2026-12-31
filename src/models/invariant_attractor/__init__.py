"""Invariant Attractor package: fixed normal-telemetry memory without Context->Target forecasting.

Exposes the Quotient-ZCA detector and strictly causal, shift-invariant (window-centered)
components with zero ``src.scoring`` dependencies:
  - Flagship: ``QuotientZCA`` (window-centered causal multiscale Conv1d encoder + closed-form ZCA/ridge head)
  - Score field variant: ``QuotientScoreAttractor`` (denoising score matching MLP)
  - Level monitor: ``GaugeSubspaceLevel`` (cross-channel window-mean PCA orthogonal residual)
  - Parameter-free fusion & baseline: ``TwoTimescaleInvariantFusion`` & ``local_centered_multilag_residual``
"""

from __future__ import annotations

from src.models.invariant_attractor.gauge_subspace import (
    DEFAULT_MAX_RANK_FRAC,
    DEFAULT_VAR_THRESHOLD,
    GaugeSubspaceLevel,
    TwoTimescaleInvariantFusion,
    local_centered_multilag_residual,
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
    window_center,
)
from src.models.invariant_attractor.quotient_zca import CHECKPOINT_FORMAT_VERSION, QuotientZCA

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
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
    "local_centered_multilag_residual",
    "local_galilean_multilag_residual",
    "vicreg_var_cov_loss",
    "window_center",
]
