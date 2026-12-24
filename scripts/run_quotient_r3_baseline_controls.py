#!/usr/bin/env python3
"""Third-Pass TNNLS Audit: Representative Baseline Dev-19 Tuning & Window-Matched Factorial.

Implements Sections 8.2 & 8.3 of the Third-Pass IEEE TNNLS Review:
  Part A (Dev-19 Tuning Fairness): Tune Centered-CATCH, NCAD, and Centered-AE over a small
    Dev-19-only grid (6 configs per baseline), freeze the single Dev-19 winner per baseline,
    and evaluate frozen on Archive-118 (3 seeds) with pA@5, pA@1, Macro9, tFPR, and FPR_clean.
  Part B (Window-Matched Factorial on Archive-118, 3 seeds):
    - Quotient-ZCA (W = 320) vs. existing W = 64
    - Centered-CATCH (W = 64) vs. existing W = 320
    - NCAD (W = 64: context=48, suspect=16) vs. existing W = 320
    Recording pA@5, pA@1, Macro9, hFPR, tFPR, and 320-step clean-context FPR_clean.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.config import CSMConfig
from src.engine.builder import build_encoder
from src.models.baselines.catch import CATCH
from src.models.encoders.tcn_encoder import contrastive_loss
from src.models.losses.anomaly_injector import AnomalyInjectionConfig, ContextualAnomalyInjector

from scripts._quotient_rev3_helpers import DEFAULT_U, REPORTS, encode_pre_sphere_std, fit_shared_vicreg_encoder, lift_dict, make_tr_windows
from scripts._quotient_rev_models import ENC_BATCH, PrecisionMemory
from scripts.run_centered_sota_factorial import CenteredWindowWrapper
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_galilean_ljepa_frozen_eval import SEEDS
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_option_a_verification import ConvMLPAE, _extract_pair
from scripts.run_quotient_r3_core_controls import _eval_stream_scores
from scripts.run_quotient_reviewer_ablations import _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

# 6-point Dev-19-only tuning grids per representative baseline
CATCH_GRID: tuple[dict[str, Any], ...] = (
    {"tag": "lr3e-4_d32", "lr": 3e-4, "d_model": 32, "epochs": 15},
    {"tag": "lr1e-3_d32", "lr": 1e-3, "d_model": 32, "epochs": 15},
    {"tag": "lr3e-3_d32", "lr": 3e-3, "d_model": 32, "epochs": 15},
    {"tag": "lr3e-4_d64", "lr": 3e-4, "d_model": 64, "epochs": 15},
    {"tag": "lr1e-3_d64", "lr": 1e-3, "d_model": 64, "epochs": 15},
    {"tag": "lr3e-3_d64", "lr": 3e-3, "d_model": 64, "epochs": 15},
)
NCAD_GRID: tuple[dict[str, Any], ...] = (
    {"tag": "lr3e-4_m0.5", "lr": 3e-4, "margin": 0.5, "epochs": 15},
    {"tag": "lr1e-3_m0.5", "lr": 1e-3, "margin": 0.5, "epochs": 15},
    {"tag": "lr3e-3_m0.5", "lr": 3e-3, "margin": 0.5, "epochs": 15},
    {"tag": "lr3e-4_m2.0", "lr": 3e-4, "margin": 2.0, "epochs": 15},
    {"tag": "lr1e-3_m2.0", "lr": 1e-3, "margin": 2.0, "epochs": 15},
    {"tag": "lr3e-3_m2.0", "lr": 3e-3, "margin": 2.0, "epochs": 15},
)
AE_GRID: tuple[dict[str, Any], ...] = (
    {"tag": "lr3e-4_h32", "lr": 3e-4, "d_hid": 32, "d_bot": 16, "epochs": 15},
    {"tag": "lr1e-3_h32", "lr": 1e-3, "d_hid": 32, "d_bot": 16, "epochs": 15},
    {"tag": "lr3e-3_h32", "lr": 3e-3, "d_hid": 32, "d_bot": 16, "epochs": 15},
    {"tag": "lr3e-4_h64", "lr": 3e-4, "d_hid": 64, "d_bot": 32, "epochs": 15},
    {"tag": "lr1e-3_h64", "lr": 1e-3, "d_hid": 64, "d_bot": 32, "epochs": 15},
    {"tag": "lr3e-3_h64", "lr": 3e-3, "d_hid": 64, "d_bot": 32, "epochs": 15},
)


def _train_eval_catch_cfg(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device, *, seq_len: int, context_len: int,
    lr: float = 1e-3, d_model: int = 48, epochs: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    tr_sl = tr_w[:, -seq_len:, :]
    val_sl = val_mon_w[:, -seq_len:, :]
    tr_sub = tr_sl[np.linspace(0, len(tr_sl) - 1, 1536, dtype=int)] if len(tr_sl) > 1536 else tr_sl
    backbone = CATCH(c_in=int(k_ch), seq_len=int(seq_len), patch_size=16, d_model=int(d_model), n_heads=4, e_layers=2, d_ff=2 * int(d_model), dropout=0.05)
    model = CenteredWindowWrapper(backbone, kind="catch", center=True).to(device)
    opt = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub, dtype=np.float32)).to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_sl, dtype=np.float32)).to(device)
    bs = 64 if len(tr_gpu) >= 256 else 16
    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(tr_gpu[perm[i : i + bs]])
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        tot, n_v = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 64):
                vb = val_gpu[i : i + 64]
                tot += float(model.compute_loss(vb).detach().cpu().item()) * len(vb)
                n_v += len(vb)
        v_loss = tot / max(n_v, 1)
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 4:
                break
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    sc_bs = 4096 if k_ch <= 4 else (2048 if k_ch <= 16 else (512 if k_ch <= 40 else 256))

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), sc_bs):
                xb = torch.from_numpy(np.ascontiguousarray(w[i : i + sc_bs, -seq_len:, :], dtype=np.float32)).to(device)
                chunks.append(model.score_batch(xb, context_len=int(context_len)).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model, tr_gpu, val_gpu, opt, best_state
    return out


def _train_eval_ncad_cfg(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device, *, ctx_len: int, sus_len: int,
    lr: float = 1e-3, margin: float = 1.0, epochs: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    seq_len = int(ctx_len) + int(sus_len)
    tr_sl = tr_w[:, -seq_len:, :]
    val_sl = val_mon_w[:, -seq_len:, :]
    tr_sub = tr_sl[np.linspace(0, len(tr_sl) - 1, 1536, dtype=int)] if len(tr_sl) > 1536 else tr_sl
    cfg = CSMConfig(model_type="ncad", context_size=int(ctx_len), suspect_size=int(sus_len), latent_dim=32, margin=float(margin))
    model = build_encoder(cfg, input_dim=int(k_ch), device=device)
    opt = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    inj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=int(seed))
    val_inj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=int(seed) + 1)
    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    for _ in range(1, int(epochs) + 1):
        model.train()
        perm = np.random.permutation(len(tr_sub))
        for i in range(0, len(perm), bs):
            clean = tr_sub[perm[i : i + bs]]
            mod_w, lbl = inj.inject_batch(clean, int(ctx_len))
            ft = torch.from_numpy(mod_w).float().to(device)
            ct = torch.from_numpy(clean[:, :ctx_len]).float().to(device)
            lt = torch.from_numpy(lbl).float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = contrastive_loss(model(ft), model(ct), lt, margin=float(margin))
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        v_losses = []
        with torch.inference_mode():
            for i in range(0, len(val_sl), 128):
                clean = val_sl[i : i + 128]
                mod_w, lbl = val_inj.inject_batch(clean, int(ctx_len))
                ft = torch.from_numpy(mod_w).float().to(device)
                ct = torch.from_numpy(clean[:, :ctx_len]).float().to(device)
                lt = torch.from_numpy(lbl).float().to(device)
                v_losses.append(float(contrastive_loss(model(ft), model(ct), lt, margin=float(margin)).detach().cpu().item()))
        v_loss = float(np.mean(v_losses)) if v_losses else float("inf")
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 4:
                break
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), 512):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + 512, -seq_len:, :], dtype=np.float32)).to(device)
                d = torch.norm(model(b) - model(b[:, :ctx_len]), dim=-1)
                chunks.append(d.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model, opt, best_state
    return out


def _train_eval_ae_cfg(
    tr64: np.ndarray, sel64: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device, *, lr: float = 1e-3, d_hid: int = 32, d_bot: int = 16, epochs: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    model = ConvMLPAE(int(k_ch), s_len=64, d_hid=int(d_hid), d_bot=int(d_bot), center_dc=True).to(device)
    opt = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr64, dtype=np.float32)).to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(sel64[:, -64:, :], dtype=np.float32)).to(device)
    bs = 64 if len(tr_gpu) >= 256 else 16
    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(tr_gpu[perm[i : i + bs]])
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        tot, n_v = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 256):
                vb = val_gpu[i : i + 256]
                tot += float(model.compute_loss(vb).detach().cpu().item()) * len(vb)
                n_v += len(vb)
        v_loss = tot / max(n_v, 1)
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 4:
                break
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    va_obs, _ = _extract_pair(model, "ae", va_w[:, -64:, :], device, batch_size=2048)
    te_obs, _ = _extract_pair(model, "ae", te_w[:, -64:, :], device, batch_size=2048)
    del model, tr_gpu, val_gpu, opt, best_state
    return va_obs["shock"], te_obs["shock"]


def _summarize_cal005(df: pd.DataFrame) -> dict[str, Any]:
    sub = df[df["rule"] == "cal0.005"]
    mcols = ["pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr", "clean_context_fpr", "event_recall"]
    per_str = sub.groupby(["arm", "dataset", "stream"], as_index=False)[mcols].mean()
    overall = per_str.groupby("arm", as_index=False)[mcols].mean().to_dict("records")
    macro = per_str.groupby(["arm", "dataset"], as_index=False)[["pauc_er_05", "test_fpr", "clean_context_fpr"]].mean().groupby("arm", as_index=False)[["pauc_er_05", "test_fpr", "clean_context_fpr"]].mean().to_dict("records")
    return {"stream_mean": overall, "dataset_macro": macro}


def run_dev19_tuning(out_csv: Path, seeds: tuple[int, ...], device: torch.device, *, resume: bool = True, max_streams: int | None = None) -> dict[str, Any]:
    streams = _discover_suite_streams("dev19")
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows if str(r["rule"]) == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        all_arms = [f"CATCH_{c['tag']}" for c in CATCH_GRID] + [f"NCAD_{c['tag']}" for c in NCAD_GRID] + [f"AE_{c['tag']}" for c in AE_GRID]
        if all((s_key, int(sd), a) in done for sd in seeds for a in all_arms):
            continue
        train, test, y_full = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        k_ch = int(train.shape[1])
        del train, test

        for sd in seeds:
            for c in CATCH_GRID:
                arm = f"CATCH_{c['tag']}"
                if (s_key, int(sd), arm) not in done:
                    va_s, te_s = _train_eval_catch_cfg(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, seq_len=W, context_len=C, lr=c["lr"], d_model=c["d_model"], epochs=c["epochs"])
                    rows.extend(_eval_stream_scores("dev19", ds, ch, sd, arm, va_s, te_s, sp, y_full))
                    done.add((s_key, int(sd), arm))
            for c in NCAD_GRID:
                arm = f"NCAD_{c['tag']}"
                if (s_key, int(sd), arm) not in done:
                    va_s, te_s = _train_eval_ncad_cfg(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, ctx_len=C, sus_len=S, lr=c["lr"], margin=c["margin"], epochs=c["epochs"])
                    rows.extend(_eval_stream_scores("dev19", ds, ch, sd, arm, va_s, te_s, sp, y_full))
                    done.add((s_key, int(sd), arm))
            for c in AE_GRID:
                arm = f"AE_{c['tag']}"
                if (s_key, int(sd), arm) not in done:
                    va_s, te_s = _train_eval_ae_cfg(tr64, sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, lr=c["lr"], d_hid=c["d_hid"], d_bot=c["d_bot"], epochs=c["epochs"])
                    rows.extend(_eval_stream_scores("dev19", ds, ch, sd, arm, va_s, te_s, sp, y_full))
                    done.add((s_key, int(sd), arm))
        del sp, tr64, y_full
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[DEV19-TUNE {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    sm = _summarize_cal005(df)
    by_arm = {r["arm"]: r for r in sm["stream_mean"]}

    def _pick(prefix: str, grid: tuple[dict[str, Any], ...]) -> dict[str, Any]:
        best_c = max(grid, key=lambda c: float(by_arm[f"{prefix}_{c['tag']}"]["pauc_er_05"]))
        return {"selected": best_c, "dev19_metrics": by_arm[f"{prefix}_{best_c['tag']}"]}

    return {
        "dev19_summary": sm,
        "winners": {
            "Centered_CATCH": _pick("CATCH", CATCH_GRID),
            "NCAD": _pick("NCAD", NCAD_GRID),
            "Centered_AE": _pick("AE", AE_GRID),
        },
    }


def run_archive118_eval(
    winners: dict[str, Any], out_csv: Path, seeds: tuple[int, ...], device: torch.device,
    *, resume: bool = True, max_streams: int | None = None,
) -> dict[str, Any]:
    """Evaluate Dev-19-tuned baselines + Window-Matched Factorial (W=64 vs W=320) on Archive-118."""
    streams = _discover_suite_streams("archive118")
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    arms = (
        "Centered_CATCH_DevTuned_W320", "NCAD_DevTuned_W320", "Centered_AE_DevTuned_W64",
        "Quotient_ZCA_W320", "Centered_CATCH_W64", "NCAD_W64",
    )
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows if str(r["rule"]) == "cal0.005"}
    c_win = winners["Centered_CATCH"]["selected"]
    n_win = winners["NCAD"]["selected"]
    a_win = winners["Centered_AE"]["selected"]
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if all((s_key, int(sd), a) in done for sd in seeds for a in arms):
            continue
        train, test, y_full = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        tr320 = make_tr_windows(train, win_len=W)
        k_ch = int(train.shape[1])
        del train, test

        for sd in seeds:
            if (s_key, int(sd), "Centered_CATCH_DevTuned_W320") not in done:
                va_s, te_s = _train_eval_catch_cfg(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, seq_len=W, context_len=C, lr=c_win["lr"], d_model=c_win["d_model"], epochs=c_win["epochs"])
                rows.extend(_eval_stream_scores("archive118", ds, ch, sd, "Centered_CATCH_DevTuned_W320", va_s, te_s, sp, y_full))
                done.add((s_key, int(sd), "Centered_CATCH_DevTuned_W320"))
            if (s_key, int(sd), "NCAD_DevTuned_W320") not in done:
                va_s, te_s = _train_eval_ncad_cfg(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, ctx_len=C, sus_len=S, lr=n_win["lr"], margin=n_win["margin"], epochs=n_win["epochs"])
                rows.extend(_eval_stream_scores("archive118", ds, ch, sd, "NCAD_DevTuned_W320", va_s, te_s, sp, y_full))
                done.add((s_key, int(sd), "NCAD_DevTuned_W320"))
            if (s_key, int(sd), "Centered_AE_DevTuned_W64") not in done:
                va_s, te_s = _train_eval_ae_cfg(tr64, sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, lr=a_win["lr"], d_hid=a_win["d_hid"], d_bot=a_win["d_bot"], epochs=a_win["epochs"])
                rows.extend(_eval_stream_scores("archive118", ds, ch, sd, "Centered_AE_DevTuned_W64", va_s, te_s, sp, y_full))
                done.add((s_key, int(sd), "Centered_AE_DevTuned_W64"))
            if (s_key, int(sd), "Quotient_ZCA_W320") not in done:
                m320, _ = fit_shared_vicreg_encoder(tr320, k_ch, sd, device, win_len=W, vicreg_epochs=6, center=True)
                z_tr = lift_dict(encode_pre_sphere_std(m320, tr320, device, win_len=W, batch_size=ENC_BATCH, center=True))["QuotSphere"]
                z_va = lift_dict(encode_pre_sphere_std(m320, sp["va_w"], device, win_len=W, batch_size=ENC_BATCH, center=True))["QuotSphere"]
                z_te = lift_dict(encode_pre_sphere_std(m320, sp["te_w"], device, win_len=W, batch_size=ENC_BATCH, center=True))["QuotSphere"]
                del m320
                mem = PrecisionMemory("resolvent", DEFAULT_U).fit_latents(z_tr)
                rows.extend(_eval_stream_scores("archive118", ds, ch, sd, "Quotient_ZCA_W320", mem.score_latents(z_va), mem.score_latents(z_te), sp, y_full))
                done.add((s_key, int(sd), "Quotient_ZCA_W320"))
            if (s_key, int(sd), "Centered_CATCH_W64") not in done:
                va_s, te_s = _train_eval_catch_cfg(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, seq_len=64, context_len=0, lr=1e-3, d_model=48, epochs=10)
                rows.extend(_eval_stream_scores("archive118", ds, ch, sd, "Centered_CATCH_W64", va_s, te_s, sp, y_full))
                done.add((s_key, int(sd), "Centered_CATCH_W64"))
            if (s_key, int(sd), "NCAD_W64") not in done:
                va_s, te_s = _train_eval_ncad_cfg(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, sd, device, ctx_len=48, sus_len=16, lr=1e-3, margin=1.0, epochs=10)
                rows.extend(_eval_stream_scores("archive118", ds, ch, sd, "NCAD_W64", va_s, te_s, sp, y_full))
                done.add((s_key, int(sd), "NCAD_W64"))

        del sp, tr64, tr320, y_full
        gc.collect()
        if idx % 5 == 0 or idx == len(streams):
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[R3-BASE ARCH118 {idx:3d}/{len(streams)}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    atomic_write_csv(df, out_csv)
    return _summarize_cal005(df)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("all", "dev19", "arch118"), default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out-json", type=Path, default=REPORTS / "quotient_r3_baseline_controls_summary.json")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    ms = int(args.max_streams) if int(args.max_streams) > 0 else None
    dev_csv = REPORTS / "quotient_r3_dev19_baseline_tuning.csv"
    arch_csv = REPORTS / "quotient_r3_arch118_baseline_controls.csv"

    summary: dict[str, Any] = {}
    if args.part in ("all", "dev19"):
        summary["dev19_tuning"] = run_dev19_tuning(dev_csv, seeds, device, resume=not args.no_resume, max_streams=ms)
    if args.part in ("all", "arch118"):
        if "dev19_tuning" not in summary:
            prev = pd.read_csv(dev_csv)
            sm = _summarize_cal005(prev)
            by_arm = {r["arm"]: r for r in sm["stream_mean"]}
            summary["dev19_tuning"] = {
                "winners": {
                    "Centered_CATCH": {"selected": max(CATCH_GRID, key=lambda c: float(by_arm[f"CATCH_{c['tag']}"]["pauc_er_05"]))},
                    "NCAD": {"selected": max(NCAD_GRID, key=lambda c: float(by_arm[f"NCAD_{c['tag']}"]["pauc_er_05"]))},
                    "Centered_AE": {"selected": max(AE_GRID, key=lambda c: float(by_arm[f"AE_{c['tag']}"]["pauc_er_05"]))},
                }
            }
        summary["archive118_eval"] = run_archive118_eval(summary["dev19_tuning"]["winners"], arch_csv, seeds, device, resume=not args.no_resume, max_streams=ms)
    atomic_write_json(_sanitize_json(summary), args.out_json)
    print(f"\n[R3-BASE] Saved summary -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
