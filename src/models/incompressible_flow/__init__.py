"""Proposal 2 & Option A: Incompressible Divergence-Free Feature Flow (+ Multi-Horizon Quantile Continuity)."""

from src.models.incompressible_flow.mh_operators import (
    CausalFluidTrunk,
    MultiHorizonAdditiveNICEFlow,
    MultiHorizonIncompFlow,
    explicit_euler_residuals_np,
    explicit_euler_residuals_torch,
    multi_horizon_incomp_nll_loss,
)
from src.models.incompressible_flow.mh_suite import IncompQuantileMHSuite
from src.models.incompressible_flow.operators import (
    AdditiveNICEFlow,
    CausalContextEncoder,
    CayleyVorticityLayer,
    IncompressibleFlowBlock,
    IncompressibleStreamFlow,
    SymplecticStreamShearLayer,
    TracelessStrainLayer,
    UnconstrainedPredictiveEncoder,
    incompressible_nll_loss,
    unconstrained_pred_vicreg_loss,
)
from src.models.incompressible_flow.suite import IncompressibleFlowSuite

__all__ = [
    "AdditiveNICEFlow",
    "CausalContextEncoder",
    "CausalFluidTrunk",
    "CayleyVorticityLayer",
    "IncompQuantileMHSuite",
    "IncompressibleFlowBlock",
    "IncompressibleFlowSuite",
    "IncompressibleStreamFlow",
    "MultiHorizonAdditiveNICEFlow",
    "MultiHorizonIncompFlow",
    "SymplecticStreamShearLayer",
    "TracelessStrainLayer",
    "UnconstrainedPredictiveEncoder",
    "explicit_euler_residuals_np",
    "explicit_euler_residuals_torch",
    "incompressible_nll_loss",
    "multi_horizon_incomp_nll_loss",
    "unconstrained_pred_vicreg_loss",
]
