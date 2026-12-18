"""Candidate anomaly detection architectures (`PMI-DiffAD`, `Masked-CrossChannel`, `LIF-SelectiveSSM`, `PMI_Safe`).

`pmi_diff_ad`, `masked_cross_channel`, and `lif_ssm_ad` keep zero `src.scoring` imports;
`pmi_safe_ad` is imported last so parent `src.models` is already initialized.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from src.models.candidates import lif_ssm_ad, masked_cross_channel, pmi_diff_ad, pmi_safe_ad
from src.models.candidates.lif_ssm_ad import fit_and_score_stream as lif_ssm_fit_and_score
from src.models.candidates.masked_cross_channel import fit_and_score_stream as masked_xc_fit_and_score
from src.models.candidates.pmi_diff_ad import fit_and_score_stream as pmi_fit_and_score
from src.models.candidates.pmi_safe_ad import (
    CausalClamp1D,
    ChannelClampSaliency,
    SafePMIDiffADModel,
    extract_classical_pmi,
    fit_and_extract_stream,
)
from src.models.candidates.pmi_safe_ad import fit_and_score_stream as pmi_safe_fit_and_score
from src.models.candidates.masked_cross_channel import fit_and_score_stream as masked_xc_fit_and_score
from src.models.candidates.pmi_diff_ad import fit_and_score_stream as pmi_fit_and_score

CandidateFn = Callable[
    [dict[str, Any], int, int, torch.device],
    tuple[dict[str, tuple[np.ndarray, np.ndarray]], int],
]


def _make_adapter(
    fn: Callable[..., tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]],
) -> CandidateFn:
    def _run(
        sp: dict[str, Any],
        k_ch: int,
        seed: int,
        device: torch.device,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
        arms, info = fn(
            sp["tr_w"],
            sp["val_mon_w"],
            sp["post_w"],
            sp["te_w"],
            sp,
            k_ch,
            seed,
            device,
        )
        return arms, int(info.get("n_params", 0))

    return _run


CANDIDATE_BUILDERS: dict[str, CandidateFn] = {
    "PMI_DiffAD": _make_adapter(pmi_fit_and_score),
    "MaskedXC": _make_adapter(masked_xc_fit_and_score),
    "LIF_SSM": _make_adapter(lif_ssm_fit_and_score),
    "PMI_Safe": _make_adapter(pmi_safe_fit_and_score),
}

CANDIDATE_ARM_NAMES: dict[str, tuple[str, ...]] = {
    "PMI_DiffAD": ("PMI_DiffAD_Raw", "PMI_DiffAD_Clamped"),
    "MaskedXC": ("MaskedXC_Raw", "MaskedXC_Clamped"),
    "LIF_SSM": ("LIF_SSM_Membrane", "LIF_SSM_Clamped"),
    "PMI_Safe": ("PMI_Safe_Raw", "PMI_Safe_Clamp", "PMI_Safe_ChClamp", "Classical_PMI_Clamp"),
}

__all__ = [
    "CANDIDATE_ARM_NAMES",
    "CANDIDATE_BUILDERS",
    "CausalClamp1D",
    "ChannelClampSaliency",
    "SafePMIDiffADModel",
    "extract_classical_pmi",
    "fit_and_extract_stream",
    "lif_ssm_ad",
    "lif_ssm_fit_and_score",
    "masked_cross_channel",
    "masked_xc_fit_and_score",
    "pmi_diff_ad",
    "pmi_fit_and_score",
    "pmi_safe_ad",
    "pmi_safe_fit_and_score",
]
