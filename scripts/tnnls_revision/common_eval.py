"""Shared evaluation, calibration, and drift-monitoring primitives for TNNLS revision experiments.

Provides:
  - PID-scoped atomic CSV/JSON persistence (`atomic_write_csv`, `atomic_write_json`).
  - Analytical & Monte Carlo helpers for Proposition 1 (hijacker-coordinate threshold masking
    vs. exact coordinate-scale invariance of per-dial tripwires and quorums).
  - Sokal integrated autocorrelation (`tau_sokal`), effective sample size (`effective_sample_size`),
    and Moving-Block Bootstrap (`mbb_quorum_thresholds`) / Non-Overlapping Block Quantile
    calibrators for dependent nominal count series.
  - Effective embedding rank (`compute_rankme`) and `FrozenLatentDriftMonitor` for long-horizon
    progressive degradation and two-timescale hybrid detection.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.scoring.laminar_panel import (
    aggregate_vector_stream,
    build_position_drift_dials,
    stabilize_whitened_subblocks,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEVELOPMENT_STREAMS: set[tuple[str, str]] = (
    {("daphnet", c) for c in ("S01R01E1", "S02R01E0", "S02R02E0", "S03R01E0", "S03R01E1", "S03R02E0", "S09R01E2")}
    | {("genesis", "default"), ("metro", "traffic-volume"), ("swan", "sf"), ("opportunity", "S1-ADL3")}
    | {("msl", c) for c in ("C-1", "D-14", "D-15", "M-1", "P-10")}
    | {("smap", c) for c in ("A-1", "A-2", "A-7", "D-3", "P-3", "E-1", "T-2")}
)


def load_streams_19() -> list[tuple[str, str]]:
    """Return the 19 non-GHL primary streams as `(dataset, channel)` pairs."""
    text = (ROOT_DIR / "reports" / "streams_19_nonghl.txt").read_text(encoding="utf-8")
    return [tuple(line.strip().split(":")) for line in text.splitlines() if line.strip()]  # type: ignore[misc]


def acf_fft(x: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation function of a 1D series (biased estimator, FFT)."""
    arr = np.asarray(x, float) - np.mean(x)
    n = len(arr)
    if n < 4 or np.var(arr) < 1e-14:
        return np.r_[1.0, np.zeros(max(n - 1, 0))]
    f = np.fft.rfft(arr, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    return acf / acf[0]


def tau_sokal(x: np.ndarray, c: float = 5.0) -> float:
    """Sokal automatic-window integrated autocorrelation time: smallest M with M >= c * tau(M)."""
    rho = acf_fft(x)
    n = len(rho)
    if n < 4 or not np.any(rho[1:]):
        return 1.0
    taus = 1.0 + 2.0 * np.cumsum(rho[1:])
    m = np.arange(1, n)
    ok = m >= c * taus
    tau = taus[np.argmax(ok)] if ok.any() else taus[-1]
    return float(max(tau, 1.0))


def longest_nominal_run(y: np.ndarray) -> tuple[int, int]:
    """Return `(start, length)` of the longest contiguous run of `y == 0`."""
    best_s, best_n, cur_s, cur_n = 0, 0, 0, 0
    for i, v in enumerate(y):
        if v == 0:
            if cur_n == 0:
                cur_s = i
            cur_n += 1
            if cur_n > best_n:
                best_s, best_n = cur_s, cur_n
        else:
            cur_n = 0
    return best_s, best_n


def _rate_threshold(cal: np.ndarray, rate: float) -> float:
    """Threshold so that the empirical calibration alarm rate (strict `>`) is at most `rate`."""
    if rate <= 0.0 or len(cal) == 0:
        return float(np.max(cal)) + 1e-9 if len(cal) else float("inf")
    return float(np.quantile(cal, 1.0 - rate, method="higher"))


def _series(
    win_scores: tuple[np.ndarray, np.ndarray],
    len_va: int,
    len_te: int,
    mapping: str,
    context_size: int = 256,
    suspect_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vp, vm = aggregate_vector_stream(win_scores[0][:, None], len_va, context_size, suspect_size, mapping)
    tp, tm = aggregate_vector_stream(win_scores[1][:, None], len_te, context_size, suspect_size, mapping)
    return vp[vm, 0], tp[tm, 0], tm


def _conformal_pvals(z_cal: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-monitor split-conformal upper-tail p-values `(1 + #{cal >= z}) / (n_cal + 1)`."""
    n = len(z_cal)
    srt = np.sort(z_cal, axis=0)
    out = np.empty_like(z, dtype=np.float64)
    for j in range(z.shape[1]):
        ge = n - np.searchsorted(srt[:, j], z[:, j], side="left")
        out[:, j] = (1.0 + ge) / (n + 1.0)
    return out


def laminar_coordinate_z(va_ew: np.ndarray, te_ew: np.ndarray) -> dict[str, np.ndarray]:
    """Robust per-coordinate position+drift z-scores and conformal p-values on frozen L-JEPA residuals."""
    n_cal_w = len(va_ew) // 2
    abs_va = np.abs(va_ew.reshape(len(va_ew), -1))
    abs_te = np.abs(te_ew.reshape(len(te_ew), -1))
    pd_va = np.concatenate([abs_va, np.abs(va_ew.mean(axis=1))], axis=1)
    pd_te = np.concatenate([abs_te, np.abs(te_ew.mean(axis=1))], axis=1)
    med = np.median(pd_va[:n_cal_w], axis=0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(pd_va[:n_cal_w] - med), axis=0, keepdims=True) + 1e-4
    z_va, z_te = np.maximum(0.0, (pd_va - med) / mad), np.maximum(0.0, (pd_te - med) / mad)
    return {
        "abs_va": abs_va,
        "abs_te": abs_te,
        "z_va": z_va,
        "z_te": z_te,
        "q985": np.percentile(z_va[:n_cal_w], 98.5, axis=0, keepdims=True) + 1e-4,
        "p_va": _conformal_pvals(z_va[:n_cal_w], z_va),
        "p_te": _conformal_pvals(z_va[:n_cal_w], z_te),
    }


def laminar_bank_scores(va_ew: np.ndarray, te_ew: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Window-level max-z, raw top-k, and Fisher scores on frozen L-JEPA residuals."""
    zz = laminar_coordinate_z(va_ew, te_ew)
    z_va, z_te, q985 = zz["z_va"], zz["z_te"], zz["q985"]
    return [
        ("MaxZ", z_va.max(1), z_te.max(1)),
        ("TopK", (z_va > q985).sum(1).astype(np.float64), (z_te > q985).sum(1).astype(np.float64)),
        ("Fisher", -2.0 * np.log(zz["p_va"]).sum(1), -2.0 * np.log(zz["p_te"]).sum(1)),
    ]


def atomic_save_csv(df: pd.DataFrame, out_path: Path) -> None:
    """Write DataFrame atomically via PID-scoped temp file."""
    atomic_write_csv(df, out_path)


def split_train_checkpoint_block(
    train: np.ndarray, total_nominal_length: int, window_size: int = 320
) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split training history into fit and checkpoint-selection blocks."""
    n_select = max(window_size + 64, int(0.15 * total_nominal_length))
    if len(train) - n_select < window_size + 16:
        raise ValueError("Insufficient disjoint training history for checkpoint selection")
    return train[:-n_select], train[-n_select:]


def atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    """Write DataFrame to `target` atomically via PID-scoped temporary file and `os.fsync`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def atomic_write_json(payload: dict[str, Any], target: Path) -> None:
    """Write JSON dictionary to `target` atomically via PID-scoped temporary file and `os.fsync`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def effective_sample_size(series: np.ndarray) -> tuple[float, float]:
    """Return `(tau_int, n_eff)` using Sokal's automatic window estimator (`c=5`)."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.size <= 8 or float(np.std(arr)) < 1e-12:
        return 1.0, float(max(arr.size, 1))
    tau = float(max(1.0, tau_sokal(arr)))
    return tau, float(arr.size / tau)


def mbb_quorum_thresholds(
    cal_counts: np.ndarray,
    floor: float = 3.5,
    q: float = 0.995,
    safety: float = 1.12,
    block_len: int | None = None,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, float]:
    """Compute deployed, Moving-Block Bootstrap (MBB), and block-subsampled quorum thresholds.

    Parameters
    ----------
    cal_counts : np.ndarray
        1D nominal calibration switch-count series of length `N_cal`.
    floor : float
        Minimum quorum floor (`3.5` for 128-monitor L-JEPA).
    q : float
        Target nominal quantile (`0.995`).
    safety : float
        Multiplicative quorum safety factor (`1.12`).
    block_len : int | None
        Moving-block length; defaults to `clip(ceil(2 * tau_int), 16, max(16, N_cal // 4))`.
    n_boot : int
        Number of bootstrap resamples.
    seed : int
        Deterministic RNG seed.
    """
    arr = np.asarray(cal_counts, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "deployed": floor,
            "mbb_median": floor,
            "mbb_mean": floor,
            "mbb_p90": floor,
            "block_subsampled": floor,
            "block_len": 1.0,
        }

    deployed_q = float(np.percentile(arr, 100.0 * q))
    deployed = max(safety * deployed_q, floor)

    tau, _ = effective_sample_size(arr)
    if block_len is None:
        b_len = int(np.clip(np.ceil(2.0 * tau), 16, max(16, n // 4)))
    else:
        b_len = int(np.clip(block_len, 1, max(1, n)))
    b_len = min(b_len, n)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / b_len))
    max_start = max(1, n - b_len + 1)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, n_blocks * b_len)[:, :n]
    boot_samples = arr[idx]
    boot_q = np.percentile(boot_samples, 100.0 * q, axis=1)

    # Non-overlapping block-max / thinned quantile control
    stride = max(1, int(np.round(tau)))
    thinned = arr[::stride]
    thinned_q = float(np.percentile(thinned, 100.0 * q)) if thinned.size >= 10 else deployed_q

    return {
        "deployed": float(deployed),
        "mbb_median": float(max(safety * float(np.median(boot_q)), floor)),
        "mbb_mean": float(max(safety * float(np.mean(boot_q)), floor)),
        "mbb_p90": float(max(safety * float(np.percentile(boot_q, 90.0)), floor)),
        "block_subsampled": float(max(safety * thinned_q, floor)),
        "block_len": float(b_len),
    }


def compute_rankme(embeddings: np.ndarray, eps: float = 1e-7) -> float:
    """Compute effective rank `RankMe(Z) = exp(-sum_k p_k log p_k)` of `[N, D]` embeddings."""
    z = np.asarray(embeddings, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 2:
        return 1.0
    z_centered = z - z.mean(axis=0, keepdims=True)
    svals = np.linalg.svd(z_centered, full_matrices=False, compute_uv=False)
    s_sum = float(np.sum(svals))
    if s_sum <= eps:
        return 1.0
    p = svals / s_sum + eps
    p = p / np.sum(p)
    return float(np.exp(-np.sum(p * np.log(p))))


def simulate_hijacker_masking_vs_quorum(
    dim: int = 32,
    n_hijack: int = 2,
    eta: float = 5.0,
    n_fault_coords: int = 10,
    fault_amp: float = 3.8,
    n_cal: int = 2000,
    dial_q: float = 0.985,
    quorum_q: float = 0.995,
    safety: float = 1.12,
    floor: float = 3.5,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Verify Proposition 1: coordinate-scale invariance of quorum vs. scalar threshold masking."""
    rng = np.random.default_rng(seed)
    u_base = rng.standard_normal((n_cal, dim))

    scales = np.ones(dim, dtype=np.float64)
    scales[:n_hijack] = np.sqrt(1.0 + eta**2)
    u_drifted = u_base * scales[None, :]

    # 1. Global quadratic scalar detector
    s_cal_base = np.sum(u_base**2, axis=1)
    s_cal_drift = np.sum(u_drifted**2, axis=1)
    tau_glob_base = float(np.quantile(s_cal_base, quorum_q))
    tau_glob_drift = float(np.quantile(s_cal_drift, quorum_q))

    # 2. Coordinate-level tripwires & quorum (with tie-break floor -> 0 for exact homogeneity test)
    tau_coord_base = np.quantile(np.abs(u_base), dial_q, axis=0)
    tau_coord_drift = np.quantile(np.abs(u_drifted), dial_q, axis=0)
    trips_cal_base = (np.abs(u_base) > tau_coord_base[None, :]).sum(axis=1)
    trips_cal_drift = (np.abs(u_drifted) > tau_coord_drift[None, :]).sum(axis=1)
    k_quorum_base = max(safety * float(np.quantile(trips_cal_base, quorum_q)), floor)
    k_quorum_drift = max(safety * float(np.quantile(trips_cal_drift, quorum_q)), floor)

    # 3. Live fault vector on `n_fault_coords` non-hijacker coordinates while hijackers sit at 0
    u_fault = np.zeros(dim, dtype=np.float64)
    u_fault[n_hijack : n_hijack + n_fault_coords] = fault_amp
    s_fault = float(np.sum(u_fault**2))
    n_trips_fault = int(np.sum(np.abs(u_fault) > tau_coord_drift))

    return {
        "tau_glob_base": tau_glob_base,
        "tau_glob_drift": tau_glob_drift,
        "s_fault": s_fault,
        "scalar_detects_without_hijack": bool(s_fault > tau_glob_base),
        "scalar_masked_under_hijack": bool(s_fault <= tau_glob_drift),
        "k_quorum_base": float(k_quorum_base),
        "k_quorum_drift": float(k_quorum_drift),
        "quorum_exact_invariance": bool(np.array_equal(trips_cal_base, trips_cal_drift)),
        "quorum_trips_on_fault": float(n_trips_fault),
        "quorum_detects_under_hijack": bool(n_trips_fault > k_quorum_drift),
    }


@dataclass
class FrozenDriftDecision:
    """Stream-aligned scores and binary alarms from `FrozenLatentDriftMonitor`."""

    cal_scores: np.ndarray
    hold_scores: np.ndarray
    test_scores: np.ndarray
    threshold: float
    hold_pred: np.ndarray
    test_pred: np.ndarray


class FrozenLatentDriftMonitor:
    """Complementary long-horizon reference monitor for slow progressive ramps (`L >= C`).

    Anchors pre-terminal-LayerNorm or context summaries on training nominal windows (`X_fit`),
    tracks a causal EWMA trajectory (`alpha = 0.02`, ~50-step memory), scores Mahalanobis
    displacement from `X_fit`, and calibrates its alarm threshold strictly on `X_cal`.
    Requires zero changes to `LaminarJEPAModel` weights or loss.
    """

    def __init__(self, ewma_alpha: float = 0.02, reg: float = 1e-2, safety: float = 1.15, q: float = 0.995):
        self.ewma_alpha = float(ewma_alpha)
        self.reg = float(reg)
        self.safety = float(safety)
        self.q = float(q)
        self.mean_: np.ndarray | None = None
        self.prec_: np.ndarray | None = None

    @staticmethod
    @torch.no_grad()
    def extract_pre_ln_context_summaries(
        model: torch.nn.Module, windows: np.ndarray, context_len: int = 256, batch_size: int = 512
    ) -> np.ndarray:
        """Extract unnormalized fused encoder features (`fused` before terminal `F.layer_norm`) + window channel means."""
        model.eval()
        enc = getattr(model, "context_encoder", model)
        device = next(enc.parameters()).device
        chunks: list[np.ndarray] = []

        with torch.inference_mode():
            for i in range(0, len(windows), batch_size):
                ctx_np = np.ascontiguousarray(windows[i : i + batch_size, :context_len], dtype=np.float32)
                ctx = torch.from_numpy(ctx_np).to(device)
                # Combine latent summary z_ctx with standardized window mean/RMS summary so slow DC shift is preserved
                z_ctx = enc(ctx).detach().cpu().numpy().astype(np.float32)
                win_mean = ctx_np.mean(axis=1)
                win_std = ctx_np.std(axis=1)
                chunks.append(np.concatenate([z_ctx, win_mean, win_std], axis=1))
        return np.concatenate(chunks, axis=0)

    def fit_reference(self, fit_features: np.ndarray) -> None:
        """Fit reference mean and regularized inverse covariance on `X_fit` features."""
        x = np.asarray(fit_features, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        xc = x - self.mean_[None, :]
        cov = (xc.T @ xc) / max(len(x) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        inv_eigs = 1.0 / (eigvals + self.reg * max(float(np.median(eigvals)), 1.0))
        self.prec_ = (eigvecs * inv_eigs[None, :]) @ eigvecs.T

    def _causal_ewma_mahalanobis(self, features: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.prec_ is None:
            raise RuntimeError("Call fit_reference() before scoring.")
        x = np.asarray(features, dtype=np.float64) - self.mean_[None, :]
        ewma = np.empty_like(x)
        alpha = self.ewma_alpha
        ewma[0] = x[0]
        for t in range(1, len(x)):
            ewma[t] = alpha * x[t] + (1.0 - alpha) * ewma[t - 1]
        quad = np.einsum("ti,ij,tj->t", ewma, self.prec_, ewma)
        return np.sqrt(np.maximum(quad, 0.0)).astype(np.float32)

    def calibrate_and_score(
        self,
        val_features: np.ndarray,
        test_features: np.ndarray,
        n_cal_w: int,
        suspect_size: int = 64,
    ) -> FrozenDriftDecision:
        """Calibrate causal threshold on `val[:n_cal_w]` and score isolated hold + test windows."""
        v_sc = self._causal_ewma_mahalanobis(val_features)
        t_sc = self._causal_ewma_mahalanobis(test_features)
        cal_sc = v_sc[:n_cal_w]
        hold_sc = v_sc[n_cal_w + suspect_size :]
        med = float(np.median(cal_sc))
        mad = float(np.median(np.abs(cal_sc - med))) + 1e-6
        th = max(self.safety * float(np.quantile(cal_sc, self.q)), med + 6.0 * mad)
        return FrozenDriftDecision(
            cal_scores=cal_sc,
            hold_scores=hold_sc,
            test_scores=t_sc,
            threshold=th,
            hold_pred=(hold_sc > th).astype(int),
            test_pred=(t_sc > th).astype(int),
        )


# Shared panel primitives re-exported from src.scoring.laminar_panel above.


@dataclass
class QuarantinedRecalibrationController:
    """Two-stage quarantined recalibration gate separating drift detection from update permission."""

    tau_dials: np.ndarray
    k_quorum: float
    dial_q: float = 0.985
    quorum_q: float = 0.995
    safety: float = 1.12
    floor: float = 3.5
    ks_thresh: float = 0.50
    max_buffer_windows: int = 400
    state: str = "NORMAL"

    def __post_init__(self) -> None:
        self.tau_dials = np.asarray(self.tau_dials, dtype=np.float32).copy()
        self.k_quorum = float(self.k_quorum)
        self._buffer: list[np.ndarray] = []
        self._rollback_snapshot: tuple[np.ndarray, float] | None = None

    @property
    def buffer_len(self) -> int:
        return int(sum(len(chunk) for chunk in self._buffer))

    def process_batch(
        self, dials_batch: np.ndarray, ks_distance: float
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Score `dials_batch` against active thresholds; quarantine shift samples without adapting."""
        d_arr = np.asarray(dials_batch, dtype=np.float32)
        trips = (d_arr > self.tau_dials.reshape(1, -1)).sum(axis=1).astype(np.float32)
        alarms = (trips > self.k_quorum).astype(np.int64)
        if float(ks_distance) >= self.ks_thresh or self.state == "QUARANTINE_ALERT":
            self.state = "QUARANTINE_ALERT"
            remaining = self.max_buffer_windows - self.buffer_len
            if remaining > 0:
                self._buffer.append(d_arr[:remaining].copy())
        return alarms, trips, self.state

    def confirm_mode_transition(self, mode_confirmed: bool = True) -> bool:
        """Apply buffered thresholds only upon external confirmation; discard otherwise."""
        if not mode_confirmed or self.buffer_len < 16:
            self._buffer.clear()
            self.state = "NORMAL"
            return False
        buf = np.concatenate(self._buffer, axis=0)
        self._rollback_snapshot = (self.tau_dials.copy(), float(self.k_quorum))
        new_tau = (np.percentile(buf, 100.0 * self.dial_q, axis=0) + 1e-4).astype(np.float32)
        new_trips = (buf > new_tau.reshape(1, -1)).sum(axis=1)
        new_k = max(float(np.percentile(new_trips, 100.0 * self.quorum_q)) * self.safety, self.floor)
        self.tau_dials = new_tau
        self.k_quorum = float(new_k)
        self._buffer.clear()
        self.state = "NORMAL"
        return True

    def rollback(self) -> bool:
        """Restore the pre-update primary reference thresholds if a mode transition is revoked."""
        self._buffer.clear()
        self.state = "NORMAL"
        if self._rollback_snapshot is None:
            return False
        prev_tau, prev_k = self._rollback_snapshot
        self.tau_dials = prev_tau.copy()
        self.k_quorum = float(prev_k)
        return True


@torch.no_grad()
def loco_channel_attribution(
    model: torch.nn.Module,
    panel_tripwires: np.ndarray,
    x_win: np.ndarray,
    context_len: int = 256,
    w_white: np.ndarray | None = None,
    rms_raw_cal: np.ndarray | None = None,
) -> np.ndarray:
    """Leave-one-channel-out (LOCO) attribution via one batched forward pass over `[K+1, W, K]`."""
    x_arr = np.asarray(x_win, dtype=np.float32)
    if x_arr.ndim != 2 or x_arr.shape[1] < 2:
        return np.zeros(x_arr.shape[1] if x_arr.ndim == 2 else 1, dtype=np.float32)
    k_ch = int(x_arr.shape[1])
    batch_np = np.repeat(x_arr[None, :, :], k_ch + 1, axis=0)
    idx = np.arange(k_ch)
    batch_np[idx + 1, :, idx] = 0.0  # Impute standardized training mean (0.0) per left-out channel

    raw_res, white_res = model.extract_raw_and_whitened_residuals(
        batch_np, context_len=context_len, batch_size=len(batch_np)
    )
    if w_white is not None and rms_raw_cal is not None:
        ew = w_white * white_res + (1.0 - w_white) * (raw_res / rms_raw_cal)
    else:
        ew = white_res
    dials = build_position_drift_dials(ew)
    tau = np.asarray(panel_tripwires, dtype=np.float32).reshape(1, -1)
    trips = (dials > tau).sum(axis=1).astype(np.float32)
    return np.maximum(0.0, trips[0] - trips[1:])


def false_alarm_episodes_per_1k(healthy_preds: np.ndarray) -> tuple[float, float]:
    """Count contiguous false-alarm episodes per 1,000 healthy steps and mean burst length."""
    arr = (np.asarray(healthy_preds).reshape(-1) > 0.5).astype(np.int8)
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0
    n_active = int(arr.sum())
    if n_active == 0:
        return 0.0, 0.0
    padded = np.empty(n + 1, dtype=np.int8)
    padded[0] = 0
    padded[1:] = arr
    n_episodes = int(np.sum((padded[1:] == 1) & (padded[:-1] == 0)))
    return (1000.0 * n_episodes) / float(n), float(n_active) / float(n_episodes)


def _damped_whitening_factors(
    cov: np.ndarray, reg: float = 1e-3, eigen_basis: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(whitening_mat, evecs)` in float64 for symmetric ZCA or eigenbasis PCA."""
    sym = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(sym)
    pos = np.maximum(evals, 0.0)
    scales = np.sqrt(pos) / (pos + reg)
    if eigen_basis:
        return evecs * scales[None, :], evecs
    return (evecs * scales[None, :]) @ evecs.T, evecs


def fit_horizon_whitening_operator(
    fit_raw: np.ndarray,
    mode: str = "full_zca",
    reg: float = 1e-3,
) -> dict[str, Any]:
    """Fit multi-horizon residual whitening operator on `fit_raw` of shape `(N_fit, M, D)`.

    Supported `mode` values:
      - `"full_zca"`: Dense `(MD) x (MD)` symmetric ZCA square root (cross-horizon + cross-coord).
      - `"shared_kronecker_zca"`: Single shared `D x D` ZCA (`I_M (x) Omega_D^{1/2}`), zero
        cross-horizon mixing and exact commutation with horizon mean/fluctuation.
      - `"shared_kronecker_pca"`: Shared `D x D` eigenbasis PCA (`I_M (x) U_D diag(...)`),
        preserving horizon alignment across eigenmodes.
      - `"block_diag_zca"`: Independent `D x D` ZCA per horizon `m` (`(+)_{m=1}^M Omega_m^{1/2}`).
      - `"pre_dial_zca"`: Independent `D x D` ZCA per raw horizon `m` plus separate `D x D` ZCA
        on the unwhitened horizon-mean vector `mean_m(e_m - mu_m)`.
      - `"pca_eigen"`: Non-symmetric `(MD) x (MD)` eigenbasis whitening `U diag(...)` control.
    """
    r64 = np.asarray(fit_raw, dtype=np.float64)
    if r64.ndim != 3:
        raise ValueError(f"Expected 3D fit_raw (N, M, D), got {r64.shape}.")
    n_fit, m_cnt, dim = r64.shape
    mu = r64.mean(axis=0, keepdims=True)
    cent = r64 - mu

    if mode in ("full_zca", "pca_eigen"):
        flat = cent.reshape(n_fit, m_cnt * dim)
        cov = (flat.T @ flat) / max(n_fit - 1, 1)
        w_mat, u_mat = _damped_whitening_factors(cov, reg=reg, eigen_basis=(mode == "pca_eigen"))
        return {"mode": mode, "mu": mu, "w_mat": w_mat, "u_mat": u_mat}

    if mode in ("shared_kronecker_zca", "shared_kronecker_pca"):
        pooled = cent.reshape(n_fit * m_cnt, dim)
        cov_d = (pooled.T @ pooled) / max(len(pooled) - 1, 1)
        w_d, u_d = _damped_whitening_factors(cov_d, reg=reg, eigen_basis=(mode == "shared_kronecker_pca"))
        return {"mode": mode, "mu": mu, "w_d": w_d, "u_d": u_d}

    if mode == "block_diag_zca":
        w_blocks = []
        for m in range(m_cnt):
            cm = cent[:, m, :]
            cov_m = (cm.T @ cm) / max(n_fit - 1, 1)
            w_m, _ = _damped_whitening_factors(cov_m, reg=reg, eigen_basis=False)
            w_blocks.append(w_m)
        return {"mode": mode, "mu": mu, "w_blocks": np.stack(w_blocks, axis=0)}

    if mode == "pre_dial_zca":
        w_blocks = []
        for m in range(m_cnt):
            cm = cent[:, m, :]
            cov_m = (cm.T @ cm) / max(n_fit - 1, 1)
            w_m, _ = _damped_whitening_factors(cov_m, reg=reg, eigen_basis=False)
            w_blocks.append(w_m)
        c_bar = cent.mean(axis=1)
        cov_bar = (c_bar.T @ c_bar) / max(n_fit - 1, 1)
        w_bar, _ = _damped_whitening_factors(cov_bar, reg=reg, eigen_basis=False)
        return {"mode": mode, "mu": mu, "w_blocks": np.stack(w_blocks, axis=0), "w_bar": w_bar}

    raise ValueError(f"Unsupported whitening mode: {mode!r}")


def apply_horizon_whitening_operator(raw: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    """Apply fitted whitening operator from `fit_horizon_whitening_operator` to `(N, M, D)`."""
    r64 = np.asarray(raw, dtype=np.float64)
    n_win, m_cnt, dim = r64.shape
    cent = r64 - op["mu"]
    mode = str(op["mode"])
    if mode in ("full_zca", "pca_eigen"):
        return (cent.reshape(n_win, m_cnt * dim) @ op["w_mat"]).reshape(n_win, m_cnt, dim).astype(np.float32)
    if mode in ("shared_kronecker_zca", "shared_kronecker_pca"):
        return np.einsum("nmd,dk->nmk", cent, op["w_d"]).astype(np.float32)
    if mode in ("block_diag_zca", "pre_dial_zca"):
        return np.einsum("nmd,mdk->nmk", cent, op["w_blocks"]).astype(np.float32)
    raise ValueError(f"Unsupported whitening mode: {mode!r}")


def project_raw_to_eigenbasis(raw: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    """Project centered `(N, M, D)` residuals onto the same eigenbasis used by `op`."""
    r64 = np.asarray(raw, dtype=np.float64)
    n_win, m_cnt, dim = r64.shape
    cent = r64 - op["mu"]
    mode = str(op["mode"])
    if mode == "pca_eigen":
        return (cent.reshape(n_win, m_cnt * dim) @ op["u_mat"]).reshape(n_win, m_cnt, dim).astype(np.float32)
    if mode == "shared_kronecker_pca":
        return np.einsum("nmd,dk->nmk", cent, op["u_d"]).astype(np.float32)
    return cent.astype(np.float32)


def stabilize_eigenbasis_residuals(
    op: dict[str, Any],
    q_raw: np.ndarray,
    va_raw: np.ndarray,
    te_raw: np.ndarray,
    n_cal_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Internally consistent Eq. (3) shrinkage in the eigenbasis `U` of `op`."""
    q_w = apply_horizon_whitening_operator(q_raw, op)
    va_w = apply_horizon_whitening_operator(va_raw, op)
    te_w = apply_horizon_whitening_operator(te_raw, op)
    q_proj = project_raw_to_eigenbasis(q_raw, op)
    va_proj = project_raw_to_eigenbasis(va_raw, op)
    te_proj = project_raw_to_eigenbasis(te_raw, op)
    return stabilize_whitened_subblocks(va_w, te_w, va_proj, te_proj, n_cal_w, adapt_white4=q_w, adapt_raw4=q_proj)



