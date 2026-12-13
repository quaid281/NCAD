"""Isolated experimental modules for post-submission novelty exploration.

This package houses self-contained prototypes for next-generation TS-JEPA
extensions without modifying the frozen core manuscript pipeline:
  1. Continuous Hopfield (modern Ramsauer-style associative memory) context banks.
  2. Causal counterfactual context substitution (Pearl do-calculus residual scoring).
  3. Selective state-space (Mamba-style input-dependent gating) context encoders.
  4. Memoryless context substitution (learned decontamination prior).
"""

from .causal_counterfactual import (
    CounterfactualConfig,
    CounterfactualContextResult,
    CounterfactualContextSubstitutor,
)
from .hopfield_context import (
    HopfieldContextConfig,
    HopfieldContextMemory,
    HopfieldRetrieval,
)
from .mamba_ssm_encoder import (
    ExperimentalSSMContextEncoder,
    SelectiveStateSpaceBlock,
)
from .memoryless_context import (
    MemorylessContextConfig,
    MemorylessContextResult,
    MemorylessContextSubstitutor,
)

__all__ = [
    "CounterfactualConfig",
    "CounterfactualContextResult",
    "CounterfactualContextSubstitutor",
    "ExperimentalSSMContextEncoder",
    "HopfieldContextConfig",
    "HopfieldContextMemory",
    "HopfieldRetrieval",
    "MemorylessContextConfig",
    "MemorylessContextResult",
    "MemorylessContextSubstitutor",
    "SelectiveStateSpaceBlock",
]
