"""Open, Dissipative First-Principles Fluid Mechanics Anomaly Detection Package.

Exports:
  - ``ViscoelasticFrontend``: Exact float64 multi-scale Maxwell constitutive stress front-end.
  - ``CrouzeixMZFDTField``, ``PassivePronyMemoryKernel``: Complete Crouzeix LHP + Passive
    Bochner-Prony Mori-Zwanzig + Generalized 2nd-FDT operator (MATH_CATALOG #325, #093, #376).
  - ``BGKPermanenceField``, ``build_d1q5_hermite_basis``: D1Q5 Gauss-Hermite MRT-BGK kinetic
    operator with weakly reversible simplex permanence (MATH_CATALOG #364, #149).
  - ``HeteroscedasticConvControl``, ``UnconstrainedMSEConvControl``: Equal-param Strip-the-Physics
    knockout controls.
  - ``OpenFluidDetector``: Unified strictly causal training/scoring detector across all arms.
"""

from src.models.open_fluid.bgk_kinetic import BGKPermanenceField, build_d1q5_hermite_basis
from src.models.open_fluid.controls import (
    HeteroscedasticConvControl,
    UnconstrainedMSEConvControl,
    build_matched_bgk_control_hidden,
    build_matched_crouzeix_controls,
    count_params,
)
from src.models.open_fluid.crouzeix_mz import (
    CausalConvContext,
    CrouzeixMZFDTField,
    PassivePronyMemoryKernel,
    multi_horizon_fdt_loss,
)
from src.models.open_fluid.detector import OpenFluidDetector, VALID_MODES
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, ViscoelasticFrontend

__all__ = [
    "ALARM_SENTINEL",
    "BGKPermanenceField",
    "CausalConvContext",
    "CrouzeixMZFDTField",
    "HeteroscedasticConvControl",
    "OpenFluidDetector",
    "PassivePronyMemoryKernel",
    "UnconstrainedMSEConvControl",
    "VALID_MODES",
    "ViscoelasticFrontend",
    "build_d1q5_hermite_basis",
    "build_matched_bgk_control_hidden",
    "build_matched_crouzeix_controls",
    "count_params",
    "multi_horizon_fdt_loss",
]
