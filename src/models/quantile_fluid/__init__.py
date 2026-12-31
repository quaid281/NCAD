"""Proposal 1 v2: Compressible Quantile-Fluid Mechanics (Lagrangian Dilatation + Barotropic Energy)."""

from src.models.quantile_fluid.lagrangian_ops import (
    barotropic_free_energy_np,
    barotropic_free_energy_torch,
    extract_quantile_fluid_f64,
    extract_rolling_moments_f64,
    propagate_dilatation_tau_np,
    propagate_dilatation_tau_torch,
    reconstruct_brenier_quantiles_np,
    reconstruct_brenier_quantiles_torch,
)
from src.models.quantile_fluid.nets import (
    BrenierContinuityNet,
    UnconstrainedMomentNet,
    UnconstrainedQuantileNet,
)
from src.models.quantile_fluid.suite import QuantileFluidProbeSuite

__all__ = [
    "BrenierContinuityNet",
    "QuantileFluidProbeSuite",
    "UnconstrainedMomentNet",
    "UnconstrainedQuantileNet",
    "barotropic_free_energy_np",
    "barotropic_free_energy_torch",
    "extract_quantile_fluid_f64",
    "extract_rolling_moments_f64",
    "propagate_dilatation_tau_np",
    "propagate_dilatation_tau_torch",
    "reconstruct_brenier_quantiles_np",
    "reconstruct_brenier_quantiles_torch",
]
