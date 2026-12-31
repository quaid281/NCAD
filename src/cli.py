"""Command-line interface and argument parser for NCAD-CS and Quotient-ZCA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.config import CSMConfig
from src.data.data_loader import DataLoader
from src.engine.orchestrator import default_output_dir, run_experiment
from src.engine.trainer import limit_windows, resolve_device
from src.models.invariant_attractor import DEFAULT_WIN_LEN, POOL_MODES, QuotientZCA
from src.models.invariant_attractor._hardening import VALID_NAN_POLICIES, VALID_PRECISION_MODES
from src.models.registry import canonical_model_choices
from src.scoring.event_fusion import compute_metrics
from src.utils.logging_utils import setup_logging


def _sliding_windows_f64(values: np.ndarray, win_len: int) -> np.ndarray:
    """Create causal sliding windows ``(N, W, K)`` preserving float64 precision."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D telemetry array, got shape {arr.shape}.")
    if len(arr) < int(win_len):
        return np.empty((0, int(win_len), arr.shape[1]), dtype=np.float64)
    view = np.lib.stride_tricks.sliding_window_view(arr, int(win_len), axis=0)
    return np.ascontiguousarray(view.transpose(0, 2, 1), dtype=np.float64)


def _run_quotient_zca_cli(
    args: argparse.Namespace, channels: list[str], loader: DataLoader
) -> tuple[Path, pd.DataFrame]:
    """Fit/load, calibrate, score, and persist QuotientZCA runs on selected telemetry channels."""
    device = resolve_device(args.device)
    run_dir = Path(args.output_dir).resolve() if args.output_dir else default_output_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = 6 if args.epochs is None else int(args.epochs)
    win_len = int(args.win_len)

    summary_rows: list[dict] = []
    for channel_id in channels:
        t0 = time.perf_counter()
        ch_dir = run_dir / channel_id
        ch_dir.mkdir(parents=True, exist_ok=True)

        train_path = loader.train_dir / f"{channel_id}.npy"
        test_path = loader.test_dir / f"{channel_id}.npy"
        if not train_path.exists():
            raise FileNotFoundError(f"Training data not found: {train_path}")
        if not test_path.exists():
            raise FileNotFoundError(f"Test data not found: {test_path}")

        train_raw = np.load(train_path)
        test_raw = np.load(test_path)
        tr_w = _sliding_windows_f64(train_raw, win_len)
        te_w = _sliding_windows_f64(test_raw, win_len)
        tr_w = limit_windows(tr_w, args.max_train_windows)
        te_w = limit_windows(te_w, args.max_test_windows)
        if len(tr_w) == 0 or len(te_w) == 0:
            raise ValueError(f"Channel {channel_id} does not have enough samples for win_len={win_len}.")

        if args.load_model:
            det = QuotientZCA.load(args.load_model, device=device)
        else:
            det = QuotientZCA(
                input_dim=int(tr_w.shape[2]),
                win_len=win_len,
                reg=float(args.quotient_reg),
                center=not bool(args.quotient_no_center),
                pool_mode=args.quotient_pool,
                precision_mode=args.quotient_precision,
                scale_inputs=not bool(args.quotient_no_scale),
                nan_policy=args.quotient_nan_policy,
                detect_constant_channels=bool(args.quotient_const_check),
                per_sensor_check=bool(args.quotient_per_sensor),
            )
            if len(tr_w) >= 20:
                split = max(1, int(0.8 * len(tr_w)))
                fit_w, cal_w = tr_w[:split], tr_w[split:]
            else:
                fit_w, cal_w = tr_w, tr_w
            det.fit(
                fit_w,
                seed=int(args.seed),
                epochs=epochs,
                batch_size=int(args.batch_size),
                device=device,
                cal_windows=cal_w,
                calibrate_quantile=float(args.quotient_quantile),
            )

        if det.threshold_ is None:
            det.calibrate(tr_w, quantile=float(args.quotient_quantile))
        scores = det.score_windows(te_w)
        preds = (scores > float(det.threshold_)).astype(np.int8)
        det.save(ch_dir / "model.pt")
        if args.save_model and len(channels) == 1:
            det.save(args.save_model)

        labels, _ = loader._load_labels(channel_id, len(test_raw))
        aligned_labels = None if labels is None else labels[win_len - 1 : win_len - 1 + len(scores)]
        metrics = (
            compute_metrics(aligned_labels, preds.astype(np.float32), valid_mask=np.ones(len(scores), dtype=bool), use_pa=False)
            if aligned_labels is not None and len(aligned_labels) == len(scores)
            else {}
        )
        elapsed = float(time.perf_counter() - t0)
        result = {
            "channel": channel_id,
            "model_type": "quotient_zca",
            "win_len": win_len,
            "n_params": det.n_params,
            "threshold": float(det.threshold_),
            "alarm_rate": float(np.mean(preds)) if len(preds) else 0.0,
            "metrics": metrics,
            "elapsed_seconds": elapsed,
        }
        (ch_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        pd.DataFrame(
            {
                "window_index": np.arange(len(scores)),
                "window_score": scores,
                "prediction": preds.astype(np.int8),
                "label": aligned_labels if aligned_labels is not None else np.full(len(scores), np.nan),
            }
        ).to_csv(ch_dir / "window_predictions.csv", index=False)

        row = {"channel": channel_id, "score_mode": "quotient_zca", "threshold": det.threshold_, "alarm_rate": result["alarm_rate"], "elapsed_seconds": elapsed}
        row.update(metrics)
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(run_dir / "summary.csv", index=False)
    return run_dir, summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI options for NCAD-CS and Quotient-ZCA."""
    parser = argparse.ArgumentParser(description="Run NCAD-CS or Quotient-ZCA anomaly detection.")
    parser.add_argument("--channel", type=str, default=None, help="Run one channel, for example A-1.")
    parser.add_argument("--channels", type=str, nargs="+", default=None, help="Run selected channels.")
    parser.add_argument("--all", action="store_true", help="Run every channel with train and test files.")
    parser.add_argument("--list-channels", action="store_true", help="List available channels and exit.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to the data directory. Defaults to ../data.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for run outputs.")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (default: 40; 6 for quotient_zca).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument(
        "--encoder",
        type=str,
        choices=["hybrid_tcn", "multi_scale_tcn", "relational_gat", "selective_ssm", "ssm"],
        default="hybrid_tcn",
        help="Encoder architecture.",
    )
    parser.add_argument("--successor-neighbors", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=16, help="Patch size for patch_ts_jepa model.")
    parser.add_argument("--context-size", type=int, default=284, help="Historical context window size.")
    parser.add_argument("--suspect-size", type=int, default=16, help="Future suspect window size.")
    parser.add_argument(
        "--threshold-method",
        type=str,
        choices=["evt", "conformal", "adaptive_elbow", "percentile"],
        default="evt",
        help="Threshold calibration method.",
    )
    parser.add_argument("--evt-risk-level", type=float, default=1e-3, help="EVT/SPOT risk level tail probability.")
    parser.add_argument("--conformal-alpha", type=float, default=0.01, help="Conformal prediction significance level.")
    parser.add_argument(
        "--mapping-method",
        type=str,
        choices=["trailing", "smear", "last", "first", "middle", "suspect_trailing"],
        default="trailing",
        help="Window-to-point score aggregation mapping.",
    )
    parser.add_argument("--event-threshold-percentile", type=float, default=99.0)
    parser.add_argument(
        "--score-floor-percentile",
        type=float,
        default=None,
        help="Legacy fixed percentile floor override. Omit to use the adaptive elbow floor.",
    )
    parser.add_argument(
        "--manifold-uncertainty",
        action="store_true",
        help="Enable the experimental successor manifold uncertainty scorer.",
    )
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--max-test-windows", type=int, default=None)
    parser.add_argument("--max-memory-windows", type=int, default=5000)
    parser.add_argument(
        "--model-type",
        type=str,
        choices=[*canonical_model_choices(), "quotient_zca"],
        default="ts_jepa",
        help="Core model type (e.g., quotient_zca, laminar_jepa, ts_jepa, multiscale_ts_jepa, or ncad).",
    )
    parser.add_argument("--win-len", type=int, default=DEFAULT_WIN_LEN, help="Window length for quotient_zca.")
    parser.add_argument("--quotient-reg", type=float, default=1e-3, help="Precision regularization u for quotient_zca.")
    parser.add_argument("--quotient-precision", type=str, choices=list(VALID_PRECISION_MODES), default="resolvent")
    parser.add_argument("--quotient-pool", type=str, choices=list(POOL_MODES), default="full7")
    parser.add_argument("--quotient-nan-policy", type=str, choices=list(VALID_NAN_POLICIES), default="carry_forward")
    parser.add_argument("--quotient-no-scale", action="store_true", help="Disable built-in float64 channel scaling for quotient_zca.")
    parser.add_argument("--quotient-no-center", action="store_true", help="Disable within-window centering for quotient_zca.")
    parser.add_argument("--quotient-const-check", action="store_true", help="Enable constant-channel flip detection for quotient_zca.")
    parser.add_argument("--quotient-per-sensor", action="store_true", help="Enable per-sensor L_inf residual check for quotient_zca.")
    parser.add_argument("--quotient-quantile", type=float, default=0.995, help="Empirical cutoff quantile for quotient_zca.")
    parser.add_argument("--save-model", type=str, default=None, help="Save path for a single-channel quotient_zca checkpoint.")
    parser.add_argument("--load-model", type=str, default=None, help="Load an existing quotient_zca checkpoint for scoring.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Structured logger level.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI execution entry point."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    loader = DataLoader(args.data_dir)
    available_channels = loader.list_channels()
    if args.list_channels:
        print("Available channels:")
        for channel in available_channels:
            print(f"  {channel}")
        return
    if args.channel:
        channels = [args.channel]
    elif args.channels:
        channels = args.channels
    else:
        channels = available_channels if args.all else ["A-1"]
    missing = [channel for channel in channels if channel not in available_channels]
    if missing:
        raise ValueError(f"Unknown or incomplete channels: {missing}")

    if args.model_type == "quotient_zca":
        run_dir, summary = _run_quotient_zca_cli(args, channels, loader)
    else:
        config = CSMConfig(
            model_type=args.model_type,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=40 if args.epochs is None else int(args.epochs),
            batch_size=args.batch_size,
            feature_dim=args.feature_dim,
            encoder_architecture=args.encoder,
            successor_neighbors=args.successor_neighbors,
            patch_size=args.patch_size,
            context_size=args.context_size,
            suspect_size=args.suspect_size,
            threshold_method=args.threshold_method,
            evt_risk_level=args.evt_risk_level,
            conformal_alpha=args.conformal_alpha,
            mapping_method=args.mapping_method,
            event_threshold_percentile=args.event_threshold_percentile,
            score_floor_percentile=args.score_floor_percentile,
            manifold_uncertainty=args.manifold_uncertainty,
            max_train_windows=args.max_train_windows,
            max_test_windows=args.max_test_windows,
            max_memory_windows=args.max_memory_windows,
            save_plots=not args.no_plots,
            seed=int(args.seed),
            device=args.device,
        )
        run_dir, summary = run_experiment(channels, config)
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nSaved run to: {run_dir}")


if __name__ == "__main__":
    main()
