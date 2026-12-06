"""Dev-19 complexity-reduction & redundancy sweep for Laminar-JEPA-Lite (19 streams x 3 seeds).

Evaluates single-factor architectural simplifications and zero-retraining whitening/pipeline
simplifications strictly on the 19 non-GHL development streams under the disjoint 4-block
protocol (`dev19_4block`, zero label leakage, zero point adjustment). Never touches the
118-stream archive.

Trainable architecture arms (one factor flipped from deployed `Base`):
  - Base                  : 4 dense TCN blocks (F=48), K>=25 dyadic rFFT, channel_stem, M=3, 128 P+D
  - NoDyadic              : dyadic_block disabled for all K (uniform across K; reuses Base when K<25)
  - NoStem                : channel_stem and stem_gate removed
  - DepthSepTCN           : depthwise-separable TCN blocks (groups=48 + 1x1 pointwise; -58% params)
  - Depth3                : 3 TCN blocks (dilations {1,2,4})
  - Depth2                : 2 TCN blocks (dilations {1,2})
  - Filters32             : narrower width filters=32 (-52% params)
  - HorizonsM2            : M=2 target prefixes ({32, 64}, 96 P+D dials, -33% target passes)
  - SinglePassTgt         : NoDyadic + single causal T=64 target pass sliced at {16,32,64}

Zero-retraining pipeline arms (evaluated on Base's exact raw residuals):
  - Pipe_SharedZCA_Xq     : Shared 32x32 Kronecker ZCA (u=1e-3) + X_q shrinkage
  - Pipe_SharedZCA_NoXq   : Shared 32x32 Kronecker ZCA (u=1e-3), NO X_q shrinkage (drops Eq. 4)
  - Pipe_SharedZCA_u1e2   : Shared 32x32 Kronecker ZCA (u=1e-2), NO X_q shrinkage (drops Eq. 4)
  - Pipe_FullZCA_NoXq     : Full 96x96 ZCA (u=1e-3), NO X_q shrinkage (direct Eq. 4 ablation)
  - Pipe_SharedZCA_Pos96  : Shared 32x32 Kronecker ZCA (u=1e-2), NO X_q, 96 position dials only
  - Pipe_RawNoZCA_NoXq    : Training-standardized raw residuals only (no ZCA, no X_q)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "reviewer_analyses", ROOT / "scripts" / "tnnls_revision"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

from common_eval import (
    apply_horizon_whitening_operator,
    atomic_write_csv,
    atomic_write_json,
    fit_horizon_whitening_operator,
)
from run_lite_deployed_ablations import PositionOnlyLitePanel
from scripts.run_laminar_paired_benchmarks import (
    C,
    CSMConfig,
    S,
    _build_schedule,
    _split_nominal_dev_4block,
    _train_fixed_epochs,
    compute_metrics,
    event_stats,
    load_stream,
)
from src.models._jepa_utils import symmetric_sqrt_precision
from src.models.encoders.tcn_encoder import TimeFirstLayerNorm
from src.models.laminar_lite import LaminarJEPALiteModel, LaminarLiteEncoder
from src.scoring.circuit_breaker_panel import stabilize_whitened_subblocks
from src.scoring.laminar_lite_panel import PositionDriftLitePanel


class DepthSepTCNBlock(nn.Module):
    """Horizon-adaptive depthwise-separable causal TCN block (`groups=channels` + `1x1`)."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.dw1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)
        self.pw1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.dw2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm1 = TimeFirstLayerNorm(channels)
        self.norm2 = TimeFirstLayerNorm(channels)

    def effective_dilation_and_padding(self, seq_len: int) -> tuple[int, int]:
        max_d = max(1, seq_len // (2 * (self.kernel_size - 1)))
        eff_d = min(self.dilation, max_d)
        return eff_d, (self.kernel_size - 1) * eff_d

    @staticmethod
    def _run_dw(conv: nn.Conv1d, x: torch.Tensor, eff_d: int) -> torch.Tensor:
        return F.conv1d(x, conv.weight, conv.bias, stride=1, padding=0, dilation=eff_d, groups=conv.groups)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        eff_d, eff_p = self.effective_dilation_and_padding(inputs.shape[-1])
        x = F.pad(inputs, (eff_p, 0))
        x = self.norm1(F.gelu(self.pw1(self._run_dw(self.dw1, x, eff_d))))
        x = F.pad(x, (eff_p, 0))
        x = self.norm2(F.gelu(self.pw2(self._run_dw(self.dw2, x, eff_d))))
        return F.gelu(x + inputs)


class SinglePassTargetLiteModel(LaminarJEPALiteModel):
    """Runs the causal TCN target backbone ONCE on full S=64 and slices {16,32,64} before pooling."""

    @staticmethod
    def _pool_prefix(enc: LaminarLiteEncoder, t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        d = (enc.latent_dim,)
        temporal_cat = torch.cat([t2[:, :, -1], torch.max(t2, dim=2).values, torch.mean(t2, dim=2)], dim=1)
        deep_fused = torch.cat(
            [enc.temporal_dense(temporal_cat), enc.stat_dense(enc._statistical_descriptors(t2))], dim=1
        )
        z_deep = F.layer_norm(enc.bottleneck(deep_fused), d)
        tap_vec = torch.cat([enc._tap_stats(t0), enc._tap_stats(t1), enc._tap_stats(t2)], dim=1)
        z_tap = F.layer_norm(enc.tap_net(tap_vec), d)
        g = 0.5 * torch.sigmoid(enc.tap_gate)
        fused = (1.0 - g) * z_deep + g * z_tap
        if bool(enc.has_centroid.item()):
            centered = fused - enc.running_centroid.unsqueeze(0)
        elif fused.shape[0] > 1:
            centered = fused - fused.mean(dim=0, keepdim=True)
        else:
            centered = fused
        return torch.nan_to_num(F.layer_norm(centered, d))

    @torch.no_grad()
    def encode_target_prefixes(self, tgt_win: torch.Tensor) -> torch.Tensor:
        enc: LaminarLiteEncoder = self.target_encoder  # type: ignore[assignment]
        enc.eval()
        assert enc.dyadic_block is None, "SinglePassTargetLiteModel requires strictly causal encoder (no rFFT)."
        x = tgt_win.transpose(1, 2)
        if enc.channel_stem is not None and enc.stem_gate is not None and x.shape[-1] >= enc.stem_kernel:
            stem_out = F.gelu(enc.channel_stem(F.pad(x, (enc.stem_kernel - 1, 0))))
            t_idx = torch.arange(1, stem_out.shape[-1] + 1, device=x.device, dtype=x.dtype).view(1, 1, -1)
            stem_rms = torch.sqrt(torch.cumsum(stem_out.pow(2), dim=-1) / t_idx + 1.0)
            x = x + torch.tanh(enc.stem_gate) * (stem_out / stem_rms)
        x = enc.input_projection(x)
        t0 = x
        mid_idx = max(0, (len(enc.blocks) - 1) // 3)
        t1 = x
        for idx, block in enumerate(enc.blocks):
            x = block(x)
            if idx == mid_idx:
                t1 = x
        t2 = x
        lengths = self.prefix_lengths(tgt_win.shape[1], self.num_horizons)
        z_list = [self._pool_prefix(enc, t0[:, :, :s], t1[:, :, :s], t2[:, :, :s]).detach() for s in lengths]
        return torch.stack(z_list, dim=1)


def _verify_single_pass_causality(device: torch.device) -> None:
    """Assert exact zero future leakage across prefixes for SinglePassTargetLiteModel."""
    torch.manual_seed(0)
    enc = LaminarLiteEncoder(input_dim=12, dyadic_min_channels=999999)
    model = SinglePassTargetLiteModel(enc).to(device).eval()
    x1 = torch.randn(4, S, 12, device=device)
    x2 = x1.clone()
    x2[:, 16:, :] += 10.0
    z1 = model.encode_target_prefixes(x1)
    z2 = model.encode_target_prefixes(x2)
    leak_m0 = float((z1[:, 0, :] - z2[:, 0, :]).abs().max().item())
    if leak_m0 > 1e-5:
        raise RuntimeError(f"SinglePassTargetLiteModel leaked future target into m=0: {leak_m0:.3e}")


def _build_arm(arm: str, k_ch: int, device: torch.device) -> LaminarJEPALiteModel:
    dyadic_min = 999999 if arm in ("NoDyadic", "SinglePassTgt") else 25
    filters = 32 if arm == "Filters32" else 48
    tcn_layers = 3 if arm == "Depth3" else (2 if arm == "Depth2" else 4)
    horizons = 2 if arm == "HorizonsM2" else 3
    enc = LaminarLiteEncoder(
        input_dim=k_ch,
        latent_dim=32,
        filters=filters,
        tcn_layers=tcn_layers,
        dyadic_min_channels=dyadic_min,
        proj_dim=None,
    )
    if arm == "NoStem":
        enc.channel_stem = None
        enc.stem_gate = None
    elif arm == "DepthSepTCN":
        enc.blocks = nn.ModuleList([DepthSepTCNBlock(filters, kernel_size=5, dilation=2**i) for i in range(tcn_layers)])
    cls = SinglePassTargetLiteModel if arm == "SinglePassTgt" else LaminarJEPALiteModel
    return cls(enc, latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=horizons).to(device)


@torch.no_grad()
def _extract_raw_and_white_cached(
    model: LaminarJEPALiteModel, windows: np.ndarray, context_len: int = C, batch_size: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Identical to extract_raw_and_whitened_residuals, but caches Omega^{1/2} once per stream."""
    model.eval()
    device = next(model.parameters()).device
    m_cnt, dim = model.num_horizons, model.latent_dim
    fitted = bool(model.precision_fitted.item())
    omega_sqrt = symmetric_sqrt_precision(model.precision_matrix.to(torch.float32)) if fitted else None
    raw_chunks, white_chunks = [], []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
            _, _, _, z_pred, z_tgt = model.forward(batch[:, :context_len], batch[:, context_len:])
            assert z_tgt is not None
            raw = z_tgt - z_pred
            if omega_sqrt is not None:
                flat = raw.reshape(len(batch), m_cnt * dim) - model.residual_mean
                white = (flat @ omega_sqrt).reshape(len(batch), m_cnt, dim)
            else:
                white = raw
            raw_chunks.append(raw.detach().cpu().numpy().astype(np.float32))
            white_chunks.append(white.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(raw_chunks, axis=0), np.concatenate(white_chunks, axis=0)


@torch.no_grad()
def _measure_gpu_batch_ms(model: LaminarJEPALiteModel, sample_w: np.ndarray, context_len: int = C) -> float:
    """Measure median forward pass latency (ms) on one 256-window batch."""
    model.eval()
    device = next(model.parameters()).device
    n_b = min(256, len(sample_w))
    x = torch.from_numpy(np.ascontiguousarray(sample_w[:n_b])).float().to(device)
    ctx, tgt = x[:, :context_len], x[:, context_len:]
    with torch.inference_mode():
        for _ in range(3):
            model.forward(ctx, tgt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            model.forward(ctx, tgt)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)) * (256.0 / max(n_b, 1))


def _score_ew(
    panel: PositionDriftLitePanel,
    va_ew: np.ndarray,
    te_ew: np.ndarray,
    len_va: int,
    len_test: int,
    y_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    n_cal_w = len(va_ew) // 2
    bits = panel.calibrate_and_trip_windows(va_ew, te_ew, n_cal_w)
    out: dict[str, dict[str, float]] = {}
    for mapping in ("trailing", "smear"):
        dec = panel.evaluate_stream_decisions(bits, len_va, len_test, mapping)
        tl = y_test[dec.valid_mask]
        has_both = bool(np.any(tl == 1) and np.any(tl == 0))
        mt = compute_metrics(tl, dec.test_pred_balanced, scores=dec.test_switch_counts,
                             valid_mask=np.ones_like(tl, dtype=bool), use_pa=False)
        er, dl = event_stats(tl, dec.test_pred_balanced)
        pr = float(average_precision_score(tl, dec.test_switch_counts)) if has_both else 0.0
        out[mapping] = {
            "f1": float(mt.get("f1", 0.0)),
            "pr_auc": pr,
            "event_recall": float(er) if er == er else float("nan"),
            "delay": float(dl) if dl == dl else float("nan"),
            "hold_fpr": float(dec.hold_pred_balanced.mean()) if len(dec.hold_pred_balanced) > 0 else 0.0,
            "test_fpr": float(dec.test_pred_balanced[tl == 0].mean()) if np.any(tl == 0) else 0.0,
        }
    return out


def _eval_pipeline_variants(
    tr_raw: np.ndarray,
    q_raw: np.ndarray,
    va_raw: np.ndarray,
    te_raw: np.ndarray,
    va_white_full: np.ndarray,
    te_white_full: np.ndarray,
    len_va: int,
    len_test: int,
    y_test: np.ndarray,
    panel_pd: PositionDriftLitePanel,
    panel_pos: PositionOnlyLitePanel,
) -> dict[str, dict[str, dict[str, float]]]:
    n_cal_w = len(va_raw) // 2
    out: dict[str, dict[str, dict[str, float]]] = {}

    op_sh_1e3 = fit_horizon_whitening_operator(tr_raw, mode="shared_kronecker_zca", reg=1e-3)
    va_sh3 = apply_horizon_whitening_operator(va_raw, op_sh_1e3)
    te_sh3 = apply_horizon_whitening_operator(te_raw, op_sh_1e3)
    q_sh3 = apply_horizon_whitening_operator(q_raw, op_sh_1e3)
    va_sh3_xq, te_sh3_xq = stabilize_whitened_subblocks(va_sh3, te_sh3, va_raw, te_raw, n_cal_w, q_sh3, q_raw)
    out["Pipe_SharedZCA_Xq"] = _score_ew(panel_pd, va_sh3_xq, te_sh3_xq, len_va, len_test, y_test)
    out["Pipe_SharedZCA_NoXq"] = _score_ew(panel_pd, va_sh3, te_sh3, len_va, len_test, y_test)

    op_sh_1e2 = fit_horizon_whitening_operator(tr_raw, mode="shared_kronecker_zca", reg=1e-2)
    va_sh2 = apply_horizon_whitening_operator(va_raw, op_sh_1e2)
    te_sh2 = apply_horizon_whitening_operator(te_raw, op_sh_1e2)
    out["Pipe_SharedZCA_u1e2"] = _score_ew(panel_pd, va_sh2, te_sh2, len_va, len_test, y_test)
    out["Pipe_SharedZCA_Pos96"] = _score_ew(panel_pos, va_sh2, te_sh2, len_va, len_test, y_test)

    out["Pipe_FullZCA_NoXq"] = _score_ew(panel_pd, va_white_full, te_white_full, len_va, len_test, y_test)

    mu_tr = tr_raw.mean(axis=0, keepdims=True)
    rms_tr = np.sqrt(np.mean((tr_raw - mu_tr) ** 2, axis=0, keepdims=True)) + 1e-4
    out["Pipe_RawNoZCA_NoXq"] = _score_ew(panel_pd, (va_raw - mu_tr) / rms_tr, (te_raw - mu_tr) / rms_tr,
                                          len_va, len_test, y_test)
    return out


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = diffs[~np.isnan(diffs)]
    if arr.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


TRAIN_ARMS = ("Base", "NoDyadic", "NoStem", "DepthSepTCN", "Depth3", "Depth2", "Filters32", "HorizonsM2", "SinglePassTgt")


def _summarize(df: pd.DataFrame) -> dict[str, Any]:
    s_avg = df.groupby(["arm", "mapping", "stream"]).mean(numeric_only=True).reset_index()
    cols = ["f1", "pr_auc", "event_recall", "delay", "hold_fpr", "test_fpr", "params_train", "tot_mib", "batch_ms"]
    summary: dict[str, Any] = {"arms": {}, "paired_vs_base": {}, "nodyadic_k_ge_25": {}}
    all_arms = sorted(s_avg["arm"].unique())
    for mp in ("trailing", "smear"):
        sub = s_avg[s_avg["mapping"] == mp]
        summary["arms"][mp] = sub.groupby("arm")[cols].mean().to_dict(orient="index")
        base_g = sub[sub["arm"] == "Base"].set_index("stream")
        summary["paired_vs_base"][mp] = {}
        for arm in all_arms:
            if arm == "Base":
                continue
            g = sub[sub["arm"] == arm].set_index("stream").reindex(base_g.index)
            entry: dict[str, Any] = {}
            for met in ("f1", "pr_auc", "event_recall", "delay", "hold_fpr", "test_fpr"):
                d = (g[met] - base_g[met]).dropna().to_numpy(dtype=np.float64)
                entry[f"delta_{met}"] = float(d.mean()) if d.size else float("nan")
                entry[f"ci_{met}"] = _bootstrap_ci(d)
                entry[f"p_{met}"] = float(wilcoxon(d).pvalue) if d.size and not np.allclose(d, 0) else 1.0
            summary["paired_vs_base"][mp][arm] = entry
        # High-K subset (K >= 25, n=11) for NoDyadic & SinglePassTgt
        k25_streams = sorted(df[df["k_channels"] >= 25]["stream"].unique())
        sub25 = sub[sub["stream"].isin(k25_streams)]
        b25 = sub25[sub25["arm"] == "Base"].set_index("stream")
        summary["nodyadic_k_ge_25"][mp] = {"n_streams": len(k25_streams)}
        for arm in ("Base", "NoDyadic", "SinglePassTgt"):
            g25 = sub25[sub25["arm"] == arm].set_index("stream").reindex(b25.index)
            rec = {m: float(g25[m].mean()) for m in ("f1", "pr_auc", "event_recall", "delay", "hold_fpr", "test_fpr")}
            if arm != "Base":
                for met in ("f1", "event_recall", "hold_fpr"):
                    d = (g25[met] - b25[met]).dropna().to_numpy(dtype=np.float64)
                    rec[f"delta_{met}"] = float(d.mean())
                    rec[f"p_{met}"] = float(wilcoxon(d).pvalue) if d.size and not np.allclose(d, 0) else 1.0
            summary["nodyadic_k_ge_25"][mp][arm] = rec
    return summary


def main() -> None:
    out_dir = ROOT / "reports" / "latent_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "lite_parsimony_sweep_dev19.csv"
    out_json = out_dir / "lite_parsimony_sweep_dev19_summary.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _verify_single_pass_causality(device)

    schedule = _build_schedule("dev19_4block")
    panel_pd = PositionDriftLitePanel(context_size=C, suspect_size=S)
    panel_pos = PositionOnlyLitePanel(context_size=C, suspect_size=S)
    cfg = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    t_start = time.perf_counter()

    for idx, (ds, ch, seeds) in enumerate(schedule, start=1):
        key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        tr_w, q_w, va_w, te_w, len_va = _split_nominal_dev_4block(train, test)
        k_ch = int(train.shape[1])
        for sd in seeds:
            base_cached: dict[str, Any] | None = None
            for arm in TRAIN_ARMS:
                if (key, sd, arm) in done and not (arm == "Base" and (key, sd, "Pipe_RawNoZCA_NoXq") not in done):
                    continue
                if arm == "NoDyadic" and k_ch < 25 and base_cached is not None:
                    for mp, vals in base_cached["res"].items():
                        rows.append({"stream": key, "k_channels": k_ch, "seed": sd, "arm": "NoDyadic",
                                     "mapping": mp, "params_train": base_cached["p_tr"], "tot_mib": base_cached["mib"],
                                     "batch_ms": base_cached["ms"], **vals})
                    done.add((key, sd, "NoDyadic"))
                    continue
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = _build_arm(arm, k_ch, device)
                p_tr = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
                p_all = int(sum(p.numel() for p in model.parameters()))
                tot_mib = float((p_all * 4) / (1024.0 ** 2))
                _train_fixed_epochs(model, tr_w, cfg, epochs=15, device=device)
                model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
                batch_ms = _measure_gpu_batch_ms(model, va_w, context_len=C)
                va_r, va_wht = _extract_raw_and_white_cached(model, va_w, context_len=C, batch_size=512)
                te_r, te_wht = _extract_raw_and_white_cached(model, te_w, context_len=C, batch_size=512)
                q_r, q_wht = _extract_raw_and_white_cached(model, q_w, context_len=C, batch_size=512)
                tr_r = _extract_raw_and_white_cached(model, tr_w, context_len=C, batch_size=512)[0] if arm == "Base" else None
                del model

                n_cal_w = len(va_r) // 2
                va_ew, te_ew = stabilize_whitened_subblocks(va_wht, te_wht, va_r, te_r, n_cal_w, q_wht, q_r)
                res = _score_ew(panel_pd, va_ew, te_ew, len_va, len(test), y)
                if (key, sd, arm) not in done:
                    for mp, vals in res.items():
                        rows.append({"stream": key, "k_channels": k_ch, "seed": sd, "arm": arm,
                                     "mapping": mp, "params_train": p_tr, "tot_mib": tot_mib,
                                     "batch_ms": batch_ms, **vals})
                    done.add((key, sd, arm))
                if arm == "Base":
                    base_cached = {"res": res, "p_tr": p_tr, "mib": tot_mib, "ms": batch_ms}
                    assert tr_r is not None
                    pipe_res = _eval_pipeline_variants(tr_r, q_r, va_r, te_r, va_wht, te_wht,
                                                       len_va, len(test), y, panel_pd, panel_pos)
                    for pname, pres in pipe_res.items():
                        if (key, sd, pname) not in done:
                            for mp, vals in pres.items():
                                rows.append({"stream": key, "k_channels": k_ch, "seed": sd, "arm": pname,
                                             "mapping": mp, "params_train": p_tr, "tot_mib": tot_mib,
                                             "batch_ms": batch_ms, **vals})
                            done.add((key, sd, pname))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
        elapsed = time.perf_counter() - t_start
        print(f"[{idx:2d}/{len(schedule)}] {key:22s} (K={k_ch:2d}) done | elapsed={elapsed:.1f}s", flush=True)

    summary = _summarize(pd.DataFrame(rows))
    atomic_write_json(summary, out_json)
    print("\n=== SUMMARY WRITTEN ===", out_json, flush=True)


if __name__ == "__main__":
    main()
