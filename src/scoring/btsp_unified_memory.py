"""Regime-Routed Unified BTSP Slow Memory combining Proposals 2 and 3.

Routes each telemetry stream strictly from nominal X_fit statistics into one of
four mutually exclusive regimes:
  1. ``fast_only`` (ICC_tot < 0.25 or no active channels): abstain cleanly.
  2. ``stationary_ramp`` (0 < DR_macro <= ramp_max_drift): arm Proposal 2
     (BTSPStoichNullIFMemory) for ultra-slow ramp integration.
  3. ``regime_switch`` (ramp_max_drift < DR_macro <= switch_max_drift): arm
     Upgraded Proposal 3 (BTSPEpisodicEscapeMemory with ring-buffer eviction
     and relative-scale settledness) for non-stationary plateau adaptation.
  4. ``unbounded_drift`` (DR_macro > switch_max_drift): abstain safely so Tier 1
     remains uncorrupted.
"""

from __future__ import annotations

import numpy as np

from src.scoring.btsp_episodic_escape import BTSPEpisodicEscapeMemory
from src.scoring.btsp_monodict import (
    compute_anova_slow_gate,
    compute_macro_drift_ratio,
    compute_stream_slow_icc,
)
from src.scoring.btsp_stoich_null import BTSPStoichNullIFMemory


class BTSPUnifiedSlowMemory:
    """Nominal-gated regime router uniting Proposal 2 and Upgraded Proposal 3."""

    def __init__(
        self,
        context_len: int = 256,
        ramp_max_drift: float = 0.15,
        switch_max_drift: float = 1.15,
        max_top1_var: float = 0.80,
        ep_l_conf: int = 64,
        ep_max_online: int = 24,
        ep_rel_settle_frac: float = 0.35,
    ) -> None:
        self.context_len = int(context_len)
        self.ramp_max_drift = float(ramp_max_drift)
        self.switch_max_drift = float(switch_max_drift)
        self.max_top1_var = float(max_top1_var)
        self.ep_l_conf = int(ep_l_conf)
        self.ep_max_online = int(ep_max_online)
        self.ep_rel_settle_frac = float(ep_rel_settle_frac)

        self.regime_: str = "unfitted"
        self.icc_tot_: float = 0.0
        self.macro_drift_: float = 0.0
        self.eligible_: bool = False
        self.armed_: bool = False
        self.ep_n_added_: int = 0
        self.sub_model_: BTSPStoichNullIFMemory | BTSPEpisodicEscapeMemory | None = None

    def fit(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        tr_step: int = 16,
    ) -> "BTSPUnifiedSlowMemory":
        """Inspect nominal slow dynamics and fit the regime-appropriate slow expert."""
        g_slow, _ = compute_anova_slow_gate(
            tr_wins, sel_wins, q_wins, context_len=self.context_len
        )
        act = g_slow > 0.05
        n_act = int(np.sum(act))
        min_act = 2 if len(g_slow) >= 4 else 1
        self.icc_tot_ = compute_stream_slow_icc(tr_wins, context_len=self.context_len)
        self.macro_drift_ = (
            compute_macro_drift_ratio(tr_wins, g_slow, context_len=self.context_len)
            if n_act >= min_act
            else 0.0
        )
        self.ep_n_added_ = 0

        if self.icc_tot_ < 0.25 or n_act < min_act or float(g_slow.max()) < 0.05:
            self.regime_ = "fast_only"
            self.eligible_ = False
            self.armed_ = False
            self.sub_model_ = None
            return self

        if self.macro_drift_ <= self.ramp_max_drift:
            self.regime_ = "stationary_ramp"
            sub = BTSPStoichNullIFMemory(
                context_len=self.context_len,
                max_top1_var=self.max_top1_var,
                max_macro_drift=self.ramp_max_drift,
            ).fit(tr_wins, sel_wins, q_wins, tr_step=tr_step)
            self.sub_model_ = sub
            self.eligible_ = bool(sub.eligible_)
            self.armed_ = bool(sub.eligible_ and sub.w_if_ >= 0.05)
            return self

        if self.macro_drift_ <= self.switch_max_drift:
            self.regime_ = "regime_switch"
            sub = BTSPEpisodicEscapeMemory(
                context_len=self.context_len,
                l_conf=self.ep_l_conf,
                max_online=self.ep_max_online,
                ring_buffer=True,
                rel_settle_frac=self.ep_rel_settle_frac,
                consolidate=True,
                use_lif_brake=False,
                max_macro_drift=self.switch_max_drift,
            ).fit(tr_wins, sel_wins, q_wins, tr_step=tr_step)
            self.sub_model_ = sub
            self.eligible_ = bool(sub.eligible_)
            self.armed_ = bool(sub.eligible_ and sub.w_ep_ >= 0.05)
            return self

        self.regime_ = "unbounded_drift"
        self.eligible_ = False
        self.armed_ = False
        self.sub_model_ = None
        return self

    def transform_block(self, wins: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Score a block causally via the selected slow expert (zeros when abstaining)."""
        if self.regime_ == "unfitted":
            raise RuntimeError("BTSPUnifiedSlowMemory must be fit before calling transform_block.")
        n_steps = wins.shape[0]
        if not self.armed_ or self.sub_model_ is None or n_steps == 0:
            self.ep_n_added_ = 0
            return np.zeros((n_steps, 1, 1), dtype=np.float32), np.zeros(n_steps, dtype=np.float32)

        vec, peak = self.sub_model_.transform_block(wins, step=step)
        self.ep_n_added_ = int(getattr(self.sub_model_, "last_n_added_", 0))
        return vec, peak


__all__ = [
    "BTSPUnifiedSlowMemory",
]
