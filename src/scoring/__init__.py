"""Core scoring, calibration, and event-level fusion logic.

This subpackage contains the statistical scoring pipeline:
- 128-Monitor Position+Drift & Relational-Transition Panels (``laminar_panel``, ``relational_dial_panel``)
- EVT/GPD tail calibration (``evt_calibrator``)
- Novel drift-resilient calibrators (``novel_calibrators``)
- Window-to-point score aggregation and event-level filtering (``event_fusion``)
"""

from src.scoring.laminar_panel import (
    PositionDriftPanel,
    StreamDecision,
    aggregate_prefix_pd_stream,
    aggregate_vector_stream,
    build_position_drift_dials,
    stabilize_whitened_subblocks,
)
from src.scoring.conformal_calibrator import ConformalThresholdResult, SplitConformalCalibrator
from src.scoring.event_fusion import (
    AdaptiveScoreFloor,
    RobustStats,
    adaptive_elbow_score_floor,
    aggregate_window_scores,
    calibrate_evt_threshold,
    compute_metrics,
    confidence_over_threshold,
    dispersion_confidence,
    dynamic_weighted_smoothing,
    event_level_filter,
    fuse_evidence_scores,
    local_deviation_scores,
    moving_average,
    percentile_score_floor,
    positive_robust_z,
    robust_dispersion_floor,
    robust_stats,
    successor_manifold_uncertainty_scores,
)
from src.scoring.evt_calibrator import EVTCalibrator, EVTThresholdResult
from src.scoring.btsp_cam_memory import BTSPContentAddressableMemory
from src.scoring.btsp_delta_fwp import BTSPDeltaFWPMemory
from src.scoring.btsp_dial_panel import BTSPDialPanel, olm_localization_brake
from src.scoring.btsp_monodict import (
    BTSPMonoDictMemory,
    BTSPStaticDualMemory,
    compute_anova_slow_gate,
    compute_macro_drift_ratio,
)
from src.scoring.btsp_signed_if import BTSPSignedIFMemory, conformal_signed_rank
from src.scoring.btsp_stoich_null import BTSPStoichNullIFMemory
from src.scoring.btsp_episodic_escape import BTSPEpisodicEscapeMemory
from src.scoring.btsp_unified_memory import BTSPUnifiedSlowMemory
from src.scoring.classical_slow_baselines import (
    AdaptiveEWMAPCABaseline,
    MultivariateCUSUMBaseline,
    MultivariateEWMABaseline,
    OnlineLOONLMSBaseline,
    OnlineLOORLSBaseline,
    PCASPEBaseline,
)
from src.scoring.two_tier_panel import (
    TwoTierRelTransPanel,
    causal_bounded_rate_baseline_shift,
)
from src.scoring.relational_dial_panel import (
    DualTimescaleRelTransPanel,
    RelationalTransitionDialPanel,
    SelectiveSSMRelDialPanel,
    causal_clamped_baseline_shift,
    fit_cross_dial_attention,
    group_floored_quantile,
    scale_normalized_saliency_rms,
    selective_ssm_baseline_shift,
)
from src.scoring.novel_calibrators import (
    HalpernPrimalDualCalibrator,
    PMIConformalCalibrator,
    StoppingBandCalibrator,
)
from src.scoring.streaming_calibrator import (
    RollingSPOTCalibrator,
    StreamingQuantileCalibrator,
    compute_rolling_spot_thresholds,
    compute_streaming_quantile_thresholds,
)

__all__ = [
    "BTSPContentAddressableMemory",
    "BTSPDeltaFWPMemory",
    "BTSPMonoDictMemory",
    "BTSPStaticDualMemory",
    "BTSPSignedIFMemory",
    "BTSPStoichNullIFMemory",
    "BTSPEpisodicEscapeMemory",
    "BTSPUnifiedSlowMemory",
    "AdaptiveEWMAPCABaseline",
    "MultivariateCUSUMBaseline",
    "MultivariateEWMABaseline",
    "OnlineLOONLMSBaseline",
    "OnlineLOORLSBaseline",
    "PCASPEBaseline",
    "conformal_signed_rank",
    "BTSPDialPanel",
    "compute_anova_slow_gate",
    "compute_macro_drift_ratio",
    "TwoTierRelTransPanel",
    "causal_bounded_rate_baseline_shift",
    "olm_localization_brake",
    "PositionDriftPanel",
    "StreamDecision",
    "DualTimescaleRelTransPanel",
    "RelationalTransitionDialPanel",
    "SelectiveSSMRelDialPanel",
    "causal_clamped_baseline_shift",
    "fit_cross_dial_attention",
    "group_floored_quantile",
    "scale_normalized_saliency_rms",
    "selective_ssm_baseline_shift",
    "aggregate_prefix_pd_stream",
    "aggregate_vector_stream",
    "build_position_drift_dials",
    "stabilize_whitened_subblocks",
    "AdaptiveScoreFloor",
    "RobustStats",
    "ConformalThresholdResult",
    "SplitConformalCalibrator",
    "EVTCalibrator",
    "EVTThresholdResult",
    "HalpernPrimalDualCalibrator",
    "PMIConformalCalibrator",
    "StoppingBandCalibrator",
    "RollingSPOTCalibrator",
    "StreamingQuantileCalibrator",
    "compute_rolling_spot_thresholds",
    "compute_streaming_quantile_thresholds",
    "adaptive_elbow_score_floor",
    "aggregate_window_scores",
    "calibrate_evt_threshold",
    "compute_metrics",
    "confidence_over_threshold",
    "dispersion_confidence",
    "dynamic_weighted_smoothing",
    "event_level_filter",
    "fuse_evidence_scores",
    "local_deviation_scores",
    "moving_average",
    "percentile_score_floor",
    "positive_robust_z",
    "robust_dispersion_floor",
    "robust_stats",
    "successor_manifold_uncertainty_scores",
]
