"""Equal-parameter Strip-the-Physics knockout controls for Crouzeix-MZ-FDT and BGK-Permanence-AD.

Every control uses the EXACT same causal frontend, EXACT same causal Conv1d backbone family,
parameter-matched hidden dimension (<5% parity), and EXACT same scoring/aggregation pipeline:
  1. ``HeteroscedasticConvControl``: Strips Crouzeix LHP generator, Prony-MZ passivity, and
     2nd-FDT dissipation-to-temperature coupling; predicts (dx_pred, log_var) directly with
     the identical 1-term Gaussian NLL loss and two-sided Bath-KL score.
  2. ``CategoricalBinnedConvControl``: Instantiates ``BGKPermanenceField(..., use_mrt=False)``
     with parameter-matched hidden width (strips Hermite MRT collision, keeps D1Q5 binning + KL).
  3. ``UnconstrainedMSEConvControl``: Deterministic 1-step MSE predictor on the identical
     multi-scale Maxwell frontend (isolates one-sided MSE vs. two-sided FDT/BGK).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.open_fluid.bgk_kinetic import BGKPermanenceField
from src.models.open_fluid.crouzeix_mz import CausalConvContext, CrouzeixMZFDTField, multi_horizon_fdt_loss


def count_params(mod: nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


class HeteroscedasticConvControl(nn.Module):
    """Equal-param Strip-the-Physics knockout for CrouzeixMZFDTField (NO Crouzeix, NO Prony, NO FDT)."""

    def __init__(
        self, k_channels: int, n_scales: int = 3, *, hidden: int = 48, horizons: tuple[int, ...] = (1, 8, 64)
    ) -> None:
        super().__init__()
        self.k_channels = int(k_channels)
        self.n_scales = int(n_scales)
        self.hidden = int(hidden)
        self.horizons = tuple(int(h) for h in horizons)
        self.ctx_net = CausalConvContext(k_channels, n_scales, hidden=hidden)
        self.head_dx = nn.Linear(hidden, k_channels)
        self.head_logvar = nn.Linear(hidden, k_channels)
        nn.init.normal_(self.head_dx.weight, mean=0.0, std=0.02 / math.sqrt(max(hidden, 1)))
        nn.init.zeros_(self.head_dx.bias)
        nn.init.zeros_(self.head_logvar.weight)
        nn.init.zeros_(self.head_logvar.bias)

    def forward(self, stress_bank: torch.Tensor, primary_stress: torch.Tensor) -> dict[str, torch.Tensor]:
        t_len = primary_stress.shape[1]
        h_all = self.ctx_net(stress_bank)
        h_prev = F.pad(h_all[:, :-1, :], (0, 0, 1, 0))
        dx_pred = self.head_dx(h_prev)
        logvar = torch.clamp(self.head_logvar(h_prev), min=-9.0, max=9.0)
        temp = torch.exp(logvar)

        dx_obs = torch.zeros_like(primary_stress)
        if t_len > 1:
            dx_obs[:, 1:, :] = primary_stress[:, 1:, :] - primary_stress[:, :-1, :]
        resid = dx_obs - dx_pred
        eta = (resid * resid) / temp
        return {
            "dx_pred": dx_pred,
            "dx_obs": dx_obs,
            "resid": resid,
            "temp": temp,
            "eta": eta,
        }

    def compute_loss(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        return multi_horizon_fdt_loss(out["resid"], out["temp"], self.horizons)


class UnconstrainedMSEConvControl(nn.Module):
    """Equal-param deterministic multi-horizon MSE predictor on the identical viscoelastic frontend."""

    def __init__(
        self, k_channels: int, n_scales: int = 3, *, hidden: int = 48, horizons: tuple[int, ...] = (1, 8, 64)
    ) -> None:
        super().__init__()
        self.k_channels = int(k_channels)
        self.n_scales = int(n_scales)
        self.hidden = int(hidden)
        self.horizons = tuple(int(h) for h in horizons)
        self.ctx_net = CausalConvContext(k_channels, n_scales, hidden=hidden)
        self.head_dx = nn.Linear(hidden, k_channels)
        nn.init.normal_(self.head_dx.weight, mean=0.0, std=0.02 / math.sqrt(max(hidden, 1)))
        nn.init.zeros_(self.head_dx.bias)

    def forward(self, stress_bank: torch.Tensor, primary_stress: torch.Tensor) -> dict[str, torch.Tensor]:
        t_len = primary_stress.shape[1]
        h_all = self.ctx_net(stress_bank)
        h_prev = F.pad(h_all[:, :-1, :], (0, 0, 1, 0))
        dx_pred = self.head_dx(h_prev)

        dx_obs = torch.zeros_like(primary_stress)
        if t_len > 1:
            dx_obs[:, 1:, :] = primary_stress[:, 1:, :] - primary_stress[:, :-1, :]
        resid = dx_obs - dx_pred
        return {
            "dx_pred": dx_pred,
            "dx_obs": dx_obs,
            "resid": resid,
            "sq_err": resid * resid,
        }

    def compute_loss(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        resid = out["resid"]
        t_len = resid.shape[1]
        r0 = resid.clone()
        r0[:, 0, :] = 0.0
        cs_r = torch.cumsum(r0, dim=1)
        losses = []
        for h in self.horizons:
            if t_len <= h + 1:
                continue
            r_h = cs_r[:, h:, :] - cs_r[:, :-h, :]
            losses.append(torch.mean((r_h * r_h) / float(h)))
        if not losses:
            return torch.mean(out["sq_err"][:, 1:, :])
        return sum(losses) / float(len(losses))


def match_control_hidden(
    target_params: int,
    builder: type[nn.Module],
    k_channels: int,
    n_scales: int,
    *,
    extra_kw: dict | None = None,
    min_h: int = 16,
    max_h: int = 256,
) -> int:
    """Find hidden dimension for control model minimizing |n_params - target_params|."""
    kw = extra_kw or {}
    best_h, best_err = min_h, 10**18
    for h in range(min_h, max_h + 1, 2):
        n = count_params(builder(k_channels, n_scales, hidden=h, **kw))
        err = abs(n - target_params)
        if err < best_err:
            best_h, best_err = h, err
        if n > target_params + best_err:
            break
    return best_h


def build_matched_crouzeix_controls(
    k_channels: int, n_scales: int, ref_model: CrouzeixMZFDTField
) -> tuple[int, int]:
    """Return parameter-matched hidden widths ``(h_hetero, h_mse)`` for ``ref_model``."""
    target = count_params(ref_model)
    h_het = match_control_hidden(target, HeteroscedasticConvControl, k_channels, n_scales)
    h_mse = match_control_hidden(target, UnconstrainedMSEConvControl, k_channels, n_scales)
    return h_het, h_mse


def build_matched_bgk_control_hidden(k_channels: int, n_scales: int, ref_model: BGKPermanenceField) -> int:
    """Return parameter-matched hidden width for ``CategoricalBinnedConv`` (``use_mrt=False``)."""
    target = count_params(ref_model)
    return match_control_hidden(target, BGKPermanenceField, k_channels, n_scales, extra_kw={"use_mrt": False})
