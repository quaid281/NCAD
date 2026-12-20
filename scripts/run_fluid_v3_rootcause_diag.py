#!/usr/bin/env python3
"""Root-Cause 3-Arm Dev-19 Diagnostic (`n=19`, 3 seeds `{42, 123, 456}`).

Tests on the EXACT `FluidFlow_JEPA` / `LJEPA_Base` (`LaminarEncoder` +
`fit_resolvent_whitening` + `stabilize_whitened_subblocks` + `saliency_rms_np`):
  1. `FluidFlow_Untrained_Rand` (0 epochs, identity predictor `z_sub_pred = z_ctx`)
  2. `Galilean_FluidFlow_ZCA` (12 epochs, exact float64 prefix centering)
  3. `Galilean_LJEPA_Base_ZCA` (12 epochs, plain MLP predictor + prefix centering)
"""

from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci, _cluster_stats, _dataset_breakdown
from scripts.run_laminar_paired_benchmarks import C, S, _fast_val_checkpoint_train, load_stream
from scripts.tnnls_revision.common_eval import _series, atomic_write_csv, atomic_write_json, load_streams_19
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules, saliency_rms_np
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from src.config import CSMConfig
from src.models.fluid_laminar_jepa import FluidFlowLaminarJEPAModel
from src.models.laminar_jepa import LaminarEncoder, LaminarJEPAModel
from src.scoring.laminar_panel import stabilize_whitened_subblocks

SEEDS: tuple[int, ...] = (42, 123, 456)
ARMS: tuple[str, ...] = ("FluidFlow_Untrained_Rand", "Galilean_FluidFlow_ZCA", "Galilean_LJEPA_Base_ZCA")
OUT_CSV = ROOT / "reports" / "fluid_v3_rootcause_dev19.csv"
OUT_JSON = ROOT / "reports" / "fluid_v3_rootcause_dev19.json"
DIAG_STREAMS = ("Daphnet:S03R02E0", "Genesis:default", "MSL:C-1", "MSL:D-14", "SMAP:A-1", "SMAP:A-2", "SMAP:A-7")


def _galilean_center(ctx_w: torch.Tensor, tgt_w: Optional[torch.Tensor]) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    mu64 = ctx_w.to(torch.float64).mean(dim=1, keepdim=True)
    return (ctx_w.to(torch.float64) - mu64).to(ctx_w.dtype), (None if tgt_w is None else (tgt_w.to(torch.float64) - mu64).to(tgt_w.dtype))

class _IdentityFluidFlow(FluidFlowLaminarJEPAModel):
    def predict_horizons(self, z_ctx: torch.Tensor) -> torch.Tensor:
        return z_ctx.unsqueeze(1).expand(-1, self.num_horizons, -1)

class _GalileanFluidFlow(FluidFlowLaminarJEPAModel):
    def forward(self, ctx_win: torch.Tensor, tgt_win: Optional[torch.Tensor] = None):
        return super().forward(*_galilean_center(ctx_win, tgt_win))

class _GalileanLJEPA(LaminarJEPAModel):
    def forward(self, ctx_win: torch.Tensor, tgt_win: Optional[torch.Tensor] = None):
        return super().forward(*_galilean_center(ctx_win, tgt_win))


def _build_arm_model(arm: str, k_ch: int, device: torch.device) -> LaminarJEPAModel:
    enc = LaminarEncoder(input_dim=k_ch, latent_dim=32)
    if arm == "FluidFlow_Untrained_Rand":
        return _IdentityFluidFlow(context_encoder=enc, latent_dim=32, predictor_hidden_dim=64, num_horizons=3).to(device)
    if arm == "Galilean_FluidFlow_ZCA":
        return _GalileanFluidFlow(context_encoder=enc, latent_dim=32, predictor_hidden_dim=64, num_horizons=3).to(device)
    if arm == "Galilean_LJEPA_Base_ZCA":
        return _GalileanLJEPA(context_encoder=enc, latent_dim=32, predictor_hidden_dim=64, num_horizons=3).to(device)
    raise ValueError(f"Unknown arm: {arm}")


def _fit_and_score(
    arm: str, sp: dict[str, Any], k_ch: int, seed: int, device: torch.device, te_override: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
    model = _build_arm_model(arm, k_ch, device)
    if arm != "FluidFlow_Untrained_Rand":
        _fast_val_checkpoint_train(model, sp["tr_w"], sp["val_mon_w"], cfg, device, epochs=12, patience=4)
    model.fit_resolvent_whitening(sp["tr_w"], context_len=C, batch_size=512)
    n_params = int(sum(p.numel() for p in model.parameters()))

    te_src = sp["te_w"] if te_override is None else te_override
    post_raw, post_white = model.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=2048)
    te_raw, te_white = model.extract_raw_and_whitened_residuals(te_src, context_len=C, batch_size=2048)
    del model

    q_sl, va_sl = slice(sp["q_start"], sp["q_end"]), slice(sp["offset_va"], None)
    n_cal_w = len(sp["va_w"]) // 2
    va_ew, te_ew = stabilize_whitened_subblocks(
        post_white[va_sl], te_white, post_raw[va_sl], te_raw, n_cal_w, post_white[q_sl], post_raw[q_sl]
    )
    return saliency_rms_np(va_ew.reshape(len(va_ew), -1)), saliency_rms_np(te_ew.reshape(len(te_ew), -1)), n_params


def verify_shift_invariance(device: torch.device) -> None:
    ds, ch = load_streams_19()[0]
    train, test, _ = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    k_ch = int(train.shape[1])
    ch_std = np.maximum(np.std(sp["tr_w"].reshape(-1, k_ch), axis=0), 1e-3).astype(np.float64)
    off64 = (15.0 * ch_std).reshape(1, 1, k_ch)
    n_p = min(256, len(sp["te_w"]))
    te_b64 = np.ascontiguousarray(sp["te_w"][:n_p], dtype=np.float64)
    te_probe_f32 = np.concatenate([te_b64, te_b64 + off64], axis=0).astype(np.float32)

    prev_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        for arm in ("Galilean_FluidFlow_ZCA", "Galilean_LJEPA_Base_ZCA"):
            ts = time.perf_counter()
            _, te_p, n_params = _fit_and_score(arm, sp, k_ch, 42, device, te_override=te_probe_f32)
            abs_err = float(np.max(np.abs(te_p[:n_p] - te_p[n_p:])))
            rel_err = float(np.max(np.abs(te_p[:n_p] - te_p[n_p:]) / np.maximum(1.0, np.abs(te_p[:n_p]))))
            b64 = torch.from_numpy(np.concatenate([te_b64, te_b64 + off64], axis=0)).to(device)
            c_out, t_out = _galilean_center(b64[:, :C], b64[:, C:])
            f64_err = max(float((c_out[:n_p] - c_out[n_p:]).abs().max()), float((t_out[:n_p] - t_out[n_p:]).abs().max()))
            print(f"[SHIFT +15s] {arm:24s} | params={n_params:6d} | time={time.perf_counter() - ts:5.2f}s | f64_center={f64_err:.2e} | f32_rel={rel_err:.2e} (abs={abs_err:.2e})", flush=True)
            assert np.all(np.isfinite(te_p)) and f64_err <= 1e-12 and rel_err <= 1e-4, f"Shift failed for {arm}"
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


def run_and_summarize(device: torch.device) -> None:
    streams = load_streams_19()
    assert len(streams) == 19
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        y_tl, segs, has_both = None, None, False
        for sd in SEEDS:
            for arm in ARMS:
                ts = time.perf_counter()
                va_s, te_s, n_params = _fit_and_score(arm, sp, k_ch, sd, device)
                dt = float(time.perf_counter() - ts)
                assert np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))
                v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
                h_s = len(v_s) // 2
                if y_tl is None:
                    y_tl = y[tm]
                    segs = _fast_segs(y_tl)
                    has_both = bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
                ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01)) if has_both else {"exact_pauc_05": float("nan"), "exact_pauc_01": float("nan")}
                meta = {
                    "dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": sd,
                    "n_cal": float(len(sp["va_w"]) // 2), "n_params": n_params, "seed_time_s": dt,
                    "exact_pauc_05": float(ep["exact_pauc_05"]), "exact_pauc_01": float(ep["exact_pauc_01"]),
                }
                eval_curve_and_rules(meta, arm, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, sd, rows, include_spot=True)
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), OUT_CSV)
        print(f"[DIAG {idx:2d}/19] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_new = pd.DataFrame(rows)
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    dev19 = {f"{d}:{c}" for d, c in streams}
    refs = [
        ("reports/fluid_sota_dev19.csv", ("FluidFlow_ZCA_Softmax", "FluidFlow_RelTrans", "FluidFlow_RePanel")),
        ("reports/fluid_v2_dev19.csv", ("Unwhitened_MultiLagDiff_ZeroPred",)),
        ("reports/fluid_v3_1_dev19.csv", ("Base_MSE_MLP", "Untrained_Rand")),
    ]
    frames = [df_new]
    for rp, keep in refs:
        p = ROOT / rp
        if p.exists():
            r = pd.read_csv(p, dtype={"dataset": str, "channel": str})
            r["stream"] = r["dataset"].astype(str) + ":" + r["channel"].astype(str)
            sub = r[r["model"].isin(keep) & r["stream"].isin(dev19)].copy()
            if rp.endswith("fluid_v3_1_dev19.csv"):
                sub["model"] = "V3_1_" + sub["model"]
            frames.append(sub)
    df_all = pd.concat(frames, ignore_index=True)

    payload: dict[str, Any] = {"rules": {}, "per_dataset": {}, "key_streams": {}, "contrasts": {}}
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)
    fmt = lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"

    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        sub = df_all[df_all["rule"] == rule].copy()
        spot_pr = df_all[df_all["rule"] == "SPOT"].groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
        sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
        s_avg = sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)
        cols = [c for c in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "n_params", "seed_time_s") if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        sort_col = "pauc_er_05" if rule in ("cal0.005", "SPOT") else "er_excess_perm"
        tbl = tbl.sort_values(sort_col, ascending=False)
        payload["rules"][rule] = tbl.to_dict("records")
        print(f"\n=== ROOT-CAUSE DIAG ({rule}) ===")
        print(tbl.to_string(index=False, float_format=fmt))
        if rule == "cal0.005":
            per_ds, _ = _dataset_breakdown(s_avg, sorted(tbl["model"].tolist()))
            piv = per_ds.pivot(index="model", columns="dataset", values="pauc_er_05")
            piv["Macro6"] = piv.mean(axis=1)
            payload["per_dataset"][rule] = piv.reset_index().to_dict("records")
            print("\n=== PER-DATASET pA@5 (cal0.005) ===")
            print(piv.sort_values("Macro6", ascending=False).to_string(float_format=fmt))
            ks = s_avg[s_avg["stream"].isin(DIAG_STREAMS)].pivot(index="model", columns="stream", values="pauc_er_05")
            ks = ks[[c for c in DIAG_STREAMS if c in ks.columns]]
            payload["key_streams"][rule] = ks.reset_index().to_dict("records")
            print("\n=== DIAGNOSTIC STREAMS pA@5 (cal0.005) ===")
            print(ks.to_string(float_format=fmt))

            comp_targets = ["FluidFlow_ZCA_Softmax", "FluidFlow_Untrained_Rand", "Unwhitened_MultiLagDiff_ZeroPred", "Galilean_LJEPA_Base_ZCA", "FluidFlow_RelTrans"]
            c_rows: list[dict[str, Any]] = []
            for focal in ARMS:
                f_df = s_avg[s_avg["model"] == focal].set_index("stream")
                for col in ("pauc_er_05", "pauc_er_01", "pr_auc", "f1", "test_fpr"):
                    raw = []
                    for comp in comp_targets:
                        if comp == focal:
                            continue
                        c_df = s_avg[s_avg["model"] == comp].set_index("stream")
                        common = f_df.index.intersection(c_df.index)
                        a, b = f_df.loc[common, col].to_numpy(float), c_df.loc[common, col].to_numpy(float)
                        ds_a = f_df.loc[common, "dataset"].to_numpy()
                        diff = a - b
                        pw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                        lo, hi = _boot_ci(diff, n_boot=4000, seed=42)
                        pcl, _, _ = _cluster_stats(diff, ds_a, n_boot=4000, seed=42)
                        raw.append({"focal": focal, "comparator": comp, "metric": col, "focal_mean": float(a.mean()), "comp_mean": float(b.mean()), "diff_mean": float(diff.mean()), "ci95_low": lo, "ci95_high": hi, "p_wilcoxon": pw, "p_cluster": pcl})
                    for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
                        r["p_bh"] = float(pb)
                    c_rows.extend(raw)
            payload["contrasts"][rule] = c_rows
            print("\n=== PAIRED WILCOXON CONTRASTS (cal0.005) ===")
            print(pd.DataFrame(c_rows).to_string(index=False, float_format=fmt))

    atomic_write_json(payload, OUT_JSON)
    print(f"\nSaved root-cause diagnostic JSON -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verify_shift_invariance(dev)
    run_and_summarize(dev)
