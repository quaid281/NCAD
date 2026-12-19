"""Non-JEPA Fluid-Mechanics Neural Anomaly Detectors (`HelmholtzFluidNet`, `SpectralNSOperatorAD`, `BrenierFlowAD`)."""

from __future__ import annotations

from src.models.fluid_ad import brenier_flow_ad, helmholtz_fluid_net, spectral_ns_operator
from src.models.fluid_ad._common import (
    TailMatchedUnion,
    extract_classical_fluid64,
    extract_classical_spectral_h1,
    score_split_blocks,
)
from src.models.fluid_ad.brenier_flow_ad import BrenierFlowAD
from src.models.fluid_ad.brenier_flow_ad import fit_and_extract_stream as brenier_fit_extract
from src.models.fluid_ad.brenier_flow_ad import fit_and_score_stream as brenier_fit_score
from src.models.fluid_ad.helmholtz_fluid_net import HelmholtzFluidNet
from src.models.fluid_ad.helmholtz_fluid_net import fit_and_extract_stream as helmholtz_fit_extract
from src.models.fluid_ad.helmholtz_fluid_net import fit_and_score_stream as helmholtz_fit_score
from src.models.fluid_ad.spectral_ns_operator import SpectralNSBlock, SpectralNSOperatorAD
from src.models.fluid_ad.spectral_ns_operator import fit_and_extract_stream as spectral_ns_fit_extract
from src.models.fluid_ad.spectral_ns_operator import fit_and_score_stream as spectral_ns_fit_score

FLUID_AD_EXTRACTORS = {
    "HelmholtzFluid": helmholtz_fit_extract,
    "SpectralNS": spectral_ns_fit_extract,
    "BrenierFlow": brenier_fit_extract,
}

FLUID_AD_BUILDERS = {
    "HelmholtzFluid": helmholtz_fit_score,
    "SpectralNS": spectral_ns_fit_score,
    "BrenierFlow": brenier_fit_score,
}

__all__ = [
    "BrenierFlowAD",
    "FLUID_AD_BUILDERS",
    "FLUID_AD_EXTRACTORS",
    "HelmholtzFluidNet",
    "SpectralNSBlock",
    "SpectralNSOperatorAD",
    "TailMatchedUnion",
    "brenier_fit_extract",
    "brenier_fit_score",
    "brenier_flow_ad",
    "extract_classical_fluid64",
    "extract_classical_spectral_h1",
    "helmholtz_fit_extract",
    "helmholtz_fit_score",
    "helmholtz_fluid_net",
    "score_split_blocks",
    "spectral_ns_fit_extract",
    "spectral_ns_fit_score",
    "spectral_ns_operator",
]
