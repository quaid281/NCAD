"""Fluid V2 translation-invariant, strictly causal fluid-mechanics anomaly detectors.

Exports Phase-1 and Iteration-2 Dev-19 bake-off candidates without any `src.scoring` dependencies:
  - `MoriZwanzigGLE` (`mori_zwanzig_gle.py`)
  - `KoopmanIMEXModel` / `KoopmanIMEX` (`koopman_imex.py`)
  - `GenericFlowAD` (`generic_flow_ad.py`)
  - `GalileanLESClosure` (`galilean_les_closure.py`)
  - `GalileanVAMPKoopman` (`galilean_vamp_koopman.py`)
"""

from __future__ import annotations

from typing import Callable

from src.models.fluid_v2.galilean_les_closure import (
    GalileanLESClosure,
    fit_and_score_stream as fit_and_score_galilean_les,
)
from src.models.fluid_v2.galilean_vamp_koopman import (
    GalileanVAMPKoopman,
    fit_and_score_stream as fit_and_score_galilean_vamp_koopman,
)
from src.models.fluid_v2.generic_flow_ad import (
    GenericFlowAD,
    fit_and_score_stream as fit_and_score_generic_flow,
)
from src.models.fluid_v2.koopman_imex import (
    KoopmanIMEXModel,
    fit_and_score_stream as fit_and_score_koopman_imex,
)
from src.models.fluid_v2.mori_zwanzig_gle import (
    MoriZwanzigGLE,
    fit_and_score_stream as fit_and_score_mori_zwanzig,
)

KoopmanIMEX = KoopmanIMEXModel

FLUID_V2_RUNNERS: dict[str, Callable] = {
    "MoriZwanzigGLE": fit_and_score_mori_zwanzig,
    "KoopmanIMEX": fit_and_score_koopman_imex,
    "GenericFlowAD": fit_and_score_generic_flow,
    "GalileanLESClosure": fit_and_score_galilean_les,
    "GalileanVAMPKoopman": fit_and_score_galilean_vamp_koopman,
}

__all__ = [
    "FLUID_V2_RUNNERS",
    "GalileanLESClosure",
    "GalileanVAMPKoopman",
    "GenericFlowAD",
    "KoopmanIMEX",
    "KoopmanIMEXModel",
    "MoriZwanzigGLE",
    "fit_and_score_galilean_les",
    "fit_and_score_galilean_vamp_koopman",
    "fit_and_score_generic_flow",
    "fit_and_score_koopman_imex",
    "fit_and_score_mori_zwanzig",
]
