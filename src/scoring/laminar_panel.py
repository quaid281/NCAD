"""Position+Drift (P+D) Single-Quorum 128-Monitor Panel and Stream Projection for Laminar-JEPA (L-JEPA).

Monitors `(M + 1) * D` nonnegative dials (`M * D` sub-horizon position magnitudes +
`D` cross-horizon mean drift magnitudes = 128 monitors at `M = 3, D = 32`) governed
by a single nominal empirical quorum and stabilized multi-horizon ZCA whitening.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def stabilize_whitened_subblocks(
    va_white4: np.ndarray,
    te_white4: np.ndarray,
    va_raw4: np.ndarray,
    te_raw4: np.ndarray,
    n_cal_w: int,
    adapt_white4: np.ndarray | None = None,
    adapt_raw4: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend whitened and raw sub-block residuals per coordinate using nominal stability.

    When `adapt_white4` and `adapt_raw4` are supplied from a disjoint nominal adaptation block
    `X_q`, the blending weights `w_white` and raw RMS scales are estimated strictly on `X_q`
    and frozen before `va[:n_cal_w]` (`X_cal`) is used for threshold estimation. When omitted,
    falls back to `va[:n_cal_w]` for legacy callers.
    """
    if (adapt_white4 is None) != (adapt_raw4 is None):
        raise ValueError("adapt_white4 and adapt_raw4 must both be provided or both be None.")

    va_w = np.clip(np.nan_to_num(va_white4.astype(np.float64), nan=0.0), -100.0, 100.0)
    te_w = np.clip(np.nan_to_num(te_white4.astype(np.float64), nan=0.0), -100.0, 100.0)
    va_r = np.clip(np.nan_to_num(va_raw4.astype(np.float64), nan=0.0), -100.0, 100.0)
    te_r = np.clip(np.nan_to_num(te_raw4.astype(np.float64), nan=0.0), -100.0, 100.0)

    if adapt_white4 is not None and adapt_raw4 is not None:
        ref_w = np.clip(np.nan_to_num(adapt_white4.astype(np.float64), nan=0.0), -100.0, 100.0)
        ref_r = np.clip(np.nan_to_num(adapt_raw4.astype(np.float64), nan=0.0), -100.0, 100.0)
    else:
        ref_w = va_w[:n_cal_w]
        ref_r = va_r[:n_cal_w]

    rms_white_cal = np.sqrt(np.mean(ref_w ** 2, axis=0, keepdims=True)) + 1e-4
    rms_raw_cal = np.sqrt(np.mean(ref_r ** 2, axis=0, keepdims=True)) + 1e-4
    raw_norm_va = va_r / rms_raw_cal
    raw_norm_te = te_r / rms_raw_cal

    overfit_tau = np.maximum(0.0, rms_white_cal - 1.10) ** 2
    w_white = 1.0 / (1.0 + 2.0 * overfit_tau)
    return (
        (w_white * va_w + (1.0 - w_white) * raw_norm_va).astype(np.float64),
        (w_white * te_w + (1.0 - w_white) * raw_norm_te).astype(np.float64),
    )


def aggregate_vector_stream(
    vecs: np.ndarray,
    n_points: int,
    context_size: int,
    suspect_size: int,
    mapping: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate window-level switch vectors onto the timeline via trailing or uniform smear."""
    n_win, dim = vecs.shape
    out = np.zeros((n_points, dim), dtype=np.float64)
    counts = np.zeros(n_points, dtype=np.float64)

    if mapping == "trailing":
        idx = np.arange(n_win) + context_size + suspect_size - 1
        valid = idx < n_points
        out[idx[valid]] = vecs[valid]
        counts[idx[valid]] = 1.0
    elif mapping == "smear":
        diff_arr = np.zeros((n_points + 1, dim), dtype=np.float64)
        diff_cnt = np.zeros(n_points + 1, dtype=np.float64)
        starts = np.arange(n_win) + context_size
        ends = np.minimum(starts + suspect_size, n_points)
        valid = (starts < n_points) & (ends > starts)
        np.add.at(diff_arr, starts[valid], vecs[valid])
        np.add.at(diff_arr, ends[valid], -vecs[valid])
        np.add.at(diff_cnt, starts[valid], 1.0)
        np.add.at(diff_cnt, ends[valid], -1.0)
        out = np.cumsum(diff_arr[:-1], axis=0)
        counts = np.cumsum(diff_cnt[:-1])
        mask = counts > 0
        out[mask] /= counts[mask, None]
    else:
        raise ValueError(f"Unsupported mapping '{mapping}'. Expected 'trailing' or 'smear'.")

    return out.astype(np.float32), counts > 0


@dataclass
class StreamDecision:
    """Outputs of the 128-Monitor Position+Drift Panel on a stream timeline."""

    valid_mask: np.ndarray
    cal_switch_counts: np.ndarray
    hold_switch_counts: np.ndarray
    test_switch_counts: np.ndarray
    hold_pred_strict: np.ndarray
    test_pred_strict: np.ndarray
    hold_pred_balanced: np.ndarray
    test_pred_balanced: np.ndarray
    k_gate_strict: float
    k_gate_balanced: float


def build_position_drift_dials(ew_signed: np.ndarray) -> np.ndarray:
    """Expand `(N_win, M, D)` signed residuals into `(N_win, (M + 1) * D)` P+D monitors."""
    if ew_signed.ndim != 3:
        raise ValueError(f"Expected 3D residual array (N_win, M, D), got shape {ew_signed.shape}.")
    n_win, n_horizons, dim = ew_signed.shape
    if n_horizons < 2:
        raise ValueError(f"Expected M >= 2 horizons along axis=1, got {n_horizons}.")
    d_pos = np.abs(ew_signed).reshape(n_win, n_horizons * dim)
    d_drift = np.abs(ew_signed.mean(axis=1))
    return np.concatenate([d_pos, d_drift], axis=1)


def _prefix_spans_for_horizons(suspect_size: int, num_horizons: int) -> list[int]:
    if num_horizons == 3:
        return [max(1, suspect_size // 4), max(2, suspect_size // 2), suspect_size]
    return [
        suspect_size if m == num_horizons - 1 else max(1, ((m + 1) * suspect_size) // num_horizons)
        for m in range(num_horizons)
    ]


def aggregate_prefix_pd_stream(
    bits_pd: np.ndarray,
    n_points: int,
    context_size: int,
    suspect_size: int,
    num_horizons: int,
    mapping: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `(N_win, (M + 1) * D)` P+D switch states onto the stream timeline."""
    if mapping == "trailing":
        return aggregate_vector_stream(bits_pd, n_points, context_size, suspect_size, "trailing")
    if mapping != "smear":
        raise ValueError(f"Unsupported mapping '{mapping}'. Expected 'trailing' or 'smear'.")

    n_win, total_dim = bits_pd.shape
    dim = total_dim // (num_horizons + 1)
    diff_arr = np.zeros((n_points + 1, total_dim), dtype=np.float64)
    diff_cnt = np.zeros((n_points + 1, total_dim), dtype=np.float64)
    starts = np.arange(n_win) + context_size

    prefix_ends = _prefix_spans_for_horizons(suspect_size, num_horizons)
    spans = [(m * dim, (m + 1) * dim, prefix_ends[m]) for m in range(num_horizons)]
    spans.append((num_horizons * dim, (num_horizons + 1) * dim, suspect_size))

    for c0, c1, span_len in spans:
        e_idx = np.minimum(starts + span_len, n_points)
        valid = (starts < n_points) & (e_idx > starts)
        np.add.at(diff_arr[:, c0:c1], starts[valid], bits_pd[valid, c0:c1])
        np.add.at(diff_arr[:, c0:c1], e_idx[valid], -bits_pd[valid, c0:c1])
        np.add.at(diff_cnt[:, c0:c1], starts[valid], 1.0)
        np.add.at(diff_cnt[:, c0:c1], e_idx[valid], -1.0)

    out = np.cumsum(diff_arr[:-1], axis=0)
    cnt = np.cumsum(diff_cnt[:-1], axis=0)
    mask = cnt > 0
    out[mask] /= cnt[mask]
    valid_t = cnt[:, num_horizons * dim] > 0
    return out.astype(np.float32), valid_t


class PositionDriftPanel:
    """Single-quorum `(M + 1) * D` Position+Drift monitor panel (`128` monitors at `M=3`)."""

    def __init__(
        self,
        context_size: int = 256,
        suspect_size: int = 64,
        use_prefix_smear: bool = True,
        scale_homogeneous_floor: bool = False,
    ):
        self.context_size = context_size
        self.suspect_size = suspect_size
        self.use_prefix_smear = use_prefix_smear
        self.scale_homogeneous_floor = bool(scale_homogeneous_floor)

    def calibrate_and_trip_windows(
        self,
        va_ew: np.ndarray,
        te_ew: np.ndarray,
        n_cal_w: int,
        scale_homogeneous_floor: bool | None = None,
    ) -> dict[str, np.ndarray | int]:
        """Calibrate per-monitor 98.5th-percentile switches on `va_ew[:n_cal_w]`."""
        _, num_horizons, _ = va_ew.shape
        va_pd = build_position_drift_dials(va_ew)
        te_pd = build_position_drift_dials(te_ew)
        q_cal = np.percentile(va_pd[:n_cal_w], 98.5, axis=0, keepdims=True)
        use_homog = (
            self.scale_homogeneous_floor
            if scale_homogeneous_floor is None
            else bool(scale_homogeneous_floor)
        )
        tau = q_cal * (1.0 + 1e-4) if use_homog else q_cal + 1e-4
        return {
            "bits_pd_va": (va_pd > tau).astype(np.float32),
            "bits_pd_te": (te_pd > tau).astype(np.float32),
            "num_horizons": int(num_horizons),
        }

    def evaluate_stream_decisions(
        self,
        panel_bits: dict[str, np.ndarray | int],
        len_va: int,
        len_test: int,
        mapping: str,
    ) -> StreamDecision:
        """Project binary P+D switches onto the timeline and apply a single nominal quorum."""
        c_len, s_len = self.context_size, self.suspect_size
        bits_va = np.asarray(panel_bits["bits_pd_va"], dtype=np.float32)
        bits_te = np.asarray(panel_bits["bits_pd_te"], dtype=np.float32)
        num_horizons = int(panel_bits["num_horizons"])

        if mapping == "smear" and self.use_prefix_smear:
            va_g = bits_va.reshape(len(bits_va), num_horizons + 1, -1).sum(axis=2)
            te_g = bits_te.reshape(len(bits_te), num_horizons + 1, -1).sum(axis=2)
            vp, vm = aggregate_prefix_pd_stream(va_g, len_va, c_len, s_len, num_horizons, mapping)
            tp, tm = aggregate_prefix_pd_stream(te_g, len_test, c_len, s_len, num_horizons, mapping)
            v_cnt, t_cnt = vp[vm].sum(axis=1), tp[tm].sum(axis=1)
        else:
            vp, vm = aggregate_vector_stream(bits_va.sum(axis=1, keepdims=True), len_va, c_len, s_len, mapping)
            tp, tm = aggregate_vector_stream(bits_te.sum(axis=1, keepdims=True), len_test, c_len, s_len, mapping)
            v_cnt, t_cnt = vp[vm, 0], tp[tm, 0]
        half = len(v_cnt) // 2
        n_dials = float(bits_va.shape[1])

        floor_bal = max(2.0, 3.5 * (n_dials / 128.0))
        k_bal = max(float(np.percentile(v_cnt[:half], 99.5)) * 1.12, floor_bal)

        hold_cnt = v_cnt[half + s_len :]
        hold_bal = (hold_cnt > k_bal).astype(int)
        test_bal = (t_cnt > k_bal).astype(int)
        return StreamDecision(
            valid_mask=tm,
            cal_switch_counts=v_cnt[:half],
            hold_switch_counts=hold_cnt,
            test_switch_counts=t_cnt,
            hold_pred_strict=hold_bal,
            test_pred_strict=test_bal,
            hold_pred_balanced=hold_bal,
            test_pred_balanced=test_bal,
            k_gate_strict=k_bal,
            k_gate_balanced=k_bal,
        )


__all__ = [
    "PositionDriftPanel",
    "StreamDecision",
    "aggregate_prefix_pd_stream",
    "aggregate_vector_stream",
    "build_position_drift_dials",
    "stabilize_whitened_subblocks",
]
