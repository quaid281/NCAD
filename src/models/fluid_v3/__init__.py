"""Fluid V3.1 Unified Facade: 3-Box Galilean Macrostate Architecture & Stream Runner."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.models.fluid_v3.backbone import (
    D_LAT, EMA_DECAY, FILTERS, HORIZONS, WINDOW_LEN, GalileanParcelEncoder,
    SingleZCAScorer, compute_safe_scaler, galilean_trailing_parcels,
    resolve_horizons, slice_trailing, stride_cap,
    von_neumann_entropy_loss, whitening_defect_loss,
)
from src.models.fluid_v3.predictors import (
    LONGHORN_N_SUB, CrouzeixNonNormalPredictor, DeterministicMLPPredictor,
    HeteroscedasticSphericalPredictor, LonghornOnlinePredictor,
    SpontaneousStochasticityPredictor, build_predictor,
)

ARMS: tuple[str, ...] = (
    "Base_MSE_MLP", "SpontStoch_ES", "HeteroSpherical_vMF",
    "Crouzeix_NonNormal", "Crouzeix_NormalOnly", "Longhorn_OnlineSSM",
    "Longhorn_Hetero_vMF", "Uncentered_MSE", "Untrained_Rand",
)
NATIVE_ARMS: frozenset[str] = frozenset({"SpontStoch_ES", "HeteroSpherical_vMF", "Longhorn_Hetero_vMF"})
VN_RANK_ARMS: frozenset[str] = frozenset({"SpontStoch_ES", "HeteroSpherical_vMF", "Longhorn_Hetero_vMF"})
SUBPARCEL_ARMS: frozenset[str] = frozenset({"Longhorn_OnlineSSM", "Longhorn_Hetero_vMF"})

MAX_PARAMS, MAX_TRAIN_WINDOWS, MIN_DISJOINT_NOMINAL = 65_000, 2048, 32
TRAIN_EPOCHS, TRAIN_PATIENCE, BATCH_SIZE, INFER_BATCH_SIZE = 12, 4, 64, 2048
LR, RANK_LOSS_WEIGHT = 1e-3, 0.75


class FluidV3Model(nn.Module):
    """3-Box Fluid V3.1: Galilean Parcels -> EMA Macrostate Encoder -> Swappable Predictor."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self, k_ch: int, s_len: int = WINDOW_LEN, arm: str = "Base_MSE_MLP",
        d_lat: int = D_LAT, filters: int = FILTERS, ema_decay: float = EMA_DECAY,
    ) -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unsupported arm '{arm}'. Expected one of {ARMS}.")
        self.k_ch, self.s_len, self.arm = int(k_ch), int(s_len), arm
        self.d_lat, self.ema_decay = int(d_lat), float(ema_decay)
        self.centered = arm != "Uncentered_MSE"
        self.uses_subparcels = arm in SUBPARCEL_ARMS
        self.uses_von_neumann = arm in VN_RANK_ARMS
        self.horizons, self.c_eff = resolve_horizons(self.s_len, HORIZONS)

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch, dtype=torch.float32))
        self.register_buffer("std", torch.ones(1, 1, self.k_ch, dtype=torch.float32))
        self.online_encoder = GalileanParcelEncoder(k_ch=self.k_ch, d_lat=self.d_lat, filters=filters)
        self.ema_encoder = copy.deepcopy(self.online_encoder)
        for p in self.ema_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = build_predictor(arm=self.arm, d_lat=self.d_lat, horizons=self.horizons)

    def set_scaler(self, mean_tr: np.ndarray, std_tr: np.ndarray) -> None:
        dev = self.mean.device
        self.mean.copy_(torch.as_tensor(mean_tr, dtype=torch.float32, device=dev).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std_tr, dtype=torch.float32, device=dev).view(1, 1, self.k_ch))

    @torch.no_grad()
    def ema_update(self, decay: float | None = None) -> None:
        """Smoothly update EMA target encoder weights and centroid from online encoder."""
        alpha = 1.0 - (self.ema_decay if decay is None else float(decay))
        for p_ema, p_on in zip(self.ema_encoder.parameters(), self.online_encoder.parameters()):
            p_ema.lerp_(p_on.detach(), alpha)
        if int(self.online_encoder.centroid_ready.item()) != 0:
            if int(self.ema_encoder.centroid_ready.item()) == 0:
                self.ema_encoder.centroid.copy_(self.online_encoder.centroid)
                self.ema_encoder.centroid_ready.fill_(1)
            else:
                self.ema_encoder.centroid.lerp_(self.online_encoder.centroid, alpha)

    def _encode_targets(self, tgt_list: list[torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            self.ema_encoder.eval()
            return torch.stack([self.ema_encoder(t, update_centroid=False) for t in tgt_list], dim=1)

    def _encode_contexts(
        self, ctx_stack: torch.Tensor, *, update_centroid: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, n_h, c_eff, k_ch = ctx_stack.shape
        if self.uses_subparcels:
            chunk_len = max(1, c_eff // LONGHORN_N_SUB)
            trimmed = ctx_stack[:, :, -LONGHORN_N_SUB * chunk_len :, :]
            flat = trimmed.reshape(bsz * n_h * LONGHORN_N_SUB, chunk_len, k_ch)
            z_sub = self.online_encoder(flat, update_centroid=update_centroid).view(
                bsz, n_h, LONGHORN_N_SUB, self.d_lat
            )
            return z_sub[:, :, -1, :], z_sub
        flat = ctx_stack.reshape(bsz * n_h, c_eff, k_ch)
        return self.online_encoder(flat, update_centroid=update_centroid).view(bsz, n_h, self.d_lat), None

    def forward_step(
        self, x_win: torch.Tensor, *, update_centroid: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        """Single forward pass returning `(loss_pred, z_tgt, z_hat, aux, z_rank_ctx)`."""
        ctx_stack, tgt_list = galilean_trailing_parcels(
            x_win, mean=self.mean, std=self.std, horizons=self.horizons, centered=self.centered
        )
        z_tgt = self._encode_targets(tgt_list)
        z_ctx, z_sub = self._encode_contexts(ctx_stack, update_centroid=update_centroid)
        loss_pred, z_hat, aux = self.predictor(z_ctx, z_tgt, z_sub=z_sub)
        z_rank_ctx = z_sub.reshape(-1, self.d_lat) if z_sub is not None else z_ctx.reshape(-1, self.d_lat)
        return loss_pred, z_tgt, z_hat, aux, z_rank_ctx

    def compute_loss(self, x_win: torch.Tensor) -> torch.Tensor:
        """Strictly 2-term objective: `loss_pred + 0.75 * rank_loss`."""
        loss_pred, _, z_hat, _, z_rank_ctx = self.forward_step(x_win, update_centroid=self.training)
        z_all = torch.cat([z_rank_ctx, z_hat.reshape(-1, self.d_lat)], dim=0)
        loss_rank = von_neumann_entropy_loss(z_all) if self.uses_von_neumann else whitening_defect_loss(z_all)
        return loss_pred + RANK_LOSS_WEIGHT * loss_rank

    @torch.inference_mode()
    def extract_features(self, x_win: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """Single inference pass returning residuals `(B, M, D)`, optional `prec_scale`, and `native_score`."""
        _, z_tgt, z_hat, aux, _ = self.forward_step(x_win, update_centroid=False)
        return {"resid": z_tgt - z_hat, "prec_scale": aux.get("prec_scale"), "native_score": aux.get("native_score")}


def _train_v3_model(
    model: FluidV3Model, tr_sub: np.ndarray, val_sub: np.ndarray, seed: int,
    device: torch.device, patience: int = TRAIN_PATIENCE,
) -> float:
    """Step-calibrated AdamW + cosine schedule with dynamic EMA decay and host-CPU best snapshot."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return model.ema_decay
    tr_t = torch.from_numpy(np.ascontiguousarray(tr_sub, dtype=np.float32)).to(device)
    val_t = torch.from_numpy(np.ascontiguousarray(val_sub, dtype=np.float32)).to(device)
    n_tr = len(tr_t)
    bs = 64 if n_tr >= 256 else min(16, max(1, n_tr))
    epochs = 16 if n_tr < 256 else TRAIN_EPOCHS
    eff_ema = min(EMA_DECAY, 1.0 - 4.0 / float(max(epochs * max(1, math.ceil(n_tr / bs)), 16)))

    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    np_rng = np.random.default_rng(int(seed))
    best_val, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(np_rng.permutation(n_tr)).to(device)
        for i in range(0, len(perm), bs):
            loss = model.compute_loss(tr_t[perm[i : i + bs]])
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt.step()
            model.ema_update(decay=eff_ema)
        sched.step()

        model.eval()
        tot_loss, n_val = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_t), INFER_BATCH_SIZE):
                vb = val_t[i : i + INFER_BATCH_SIZE]
                tot_loss += float(model.compute_loss(vb).detach().cpu().item()) * len(vb)
                n_val += len(vb)
        v_metric = tot_loss / max(n_val, 1)
        if ep == 1 or v_metric < best_val - 1e-4:
            best_val, no_imp = v_metric, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if patience > 0 and ep >= 6 and no_imp >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return eff_ema


@torch.inference_mode()
def _extract_split_features(
    model: FluidV3Model, windows: np.ndarray, device: torch.device,
) -> dict[str, np.ndarray | None]:
    if len(windows) == 0:
        return {"resid": np.empty((0, len(model.horizons), model.d_lat), dtype=np.float32), "prec_scale": None, "native_score": None}
    model.eval()
    res_buf, prec_buf, nat_buf = [], [], []
    for i in range(0, len(windows), INFER_BATCH_SIZE):
        xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + INFER_BATCH_SIZE], dtype=np.float32)).to(device)
        feat = model.extract_features(xb)
        res_buf.append(feat["resid"].detach().cpu().numpy().astype(np.float32))
        if feat["prec_scale"] is not None:
            prec_buf.append(feat["prec_scale"].detach().cpu().numpy().astype(np.float32))
        if feat["native_score"] is not None:
            nat_buf.append(feat["native_score"].detach().cpu().numpy().astype(np.float32))
    return {
        "resid": np.concatenate(res_buf, axis=0),
        "prec_scale": np.concatenate(prec_buf, axis=0) if prec_buf else None,
        "native_score": np.concatenate(nat_buf, axis=0) if nat_buf else None,
    }


def fit_and_score_stream(
    tr_w: np.ndarray, val_mon_w: np.ndarray, post_w: np.ndarray, te_w: np.ndarray,
    sp: dict[str, Any], k_ch: int, seed: int, device: torch.device, arm: str = "Base_MSE_MLP",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Unified Fluid-V3.1 Dev-19 contract returning `{arm: (va_scores, te_scores)}` and metadata."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm '{arm}'. Expected one of {ARMS}.")
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    tr_sub = slice_trailing(stride_cap(tr_w, MAX_TRAIN_WINDOWS), WINDOW_LEN)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(stride_cap(val_src, MAX_TRAIN_WINDOWS), WINDOW_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    torch.manual_seed(int(seed))
    model = FluidV3Model(k_ch=int(k_ch), s_len=int(tr_sub.shape[1]), arm=arm).to(device)
    model.set_scaler(mean_tr, std_tr)
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if n_params >= MAX_PARAMS:
        raise RuntimeError(f"FluidV3Model ({arm}) param count {n_params} violates < {MAX_PARAMS} limit.")

    eff_ema = EMA_DECAY
    if arm != "Untrained_Rand":
        eff_ema = _train_v3_model(model, tr_sub, val_sub, seed=int(seed), device=device)

    sel_end = int(sp["n_sel_w"])
    sel_sl = slice(max(0, sel_end - MAX_TRAIN_WINDOWS), sel_end)
    q_sl, va_sl = slice(int(sp["q_start"]), int(sp["q_end"])), slice(int(sp["offset_va"]), None)
    nom_parts = [stride_cap(slice_trailing(p, WINDOW_LEN), MAX_TRAIN_WINDOWS) for p in (post_w[sel_sl], post_w[q_sl]) if len(p) > 0]
    nom_raw = np.concatenate(nom_parts, axis=0) if nom_parts else np.empty((0,) + tr_sub.shape[1:], dtype=np.float32)

    tr_feat = _extract_split_features(model, tr_sub, device=device)
    q_feat = _extract_split_features(model, stride_cap(nom_raw, MAX_TRAIN_WINDOWS), device=device) if len(nom_raw) >= MIN_DISJOINT_NOMINAL else None
    scorer = SingleZCAScorer().fit(
        tr_feat["resid"], tr_feat["prec_scale"],
        q_resid=None if q_feat is None else q_feat["resid"],
        prec_q=None if q_feat is None else q_feat["prec_scale"],
    )

    va_feat = _extract_split_features(model, slice_trailing(post_w[va_sl], WINDOW_LEN), device=device)
    te_feat = _extract_split_features(model, slice_trailing(te_w, WINDOW_LEN), device=device)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {
        arm: (scorer.score(va_feat["resid"], va_feat["prec_scale"]), scorer.score(te_feat["resid"], te_feat["prec_scale"]))
    }
    if arm in NATIVE_ARMS:
        va_nat = np.empty(0, dtype=np.float32) if va_feat["native_score"] is None else va_feat["native_score"]
        te_nat = np.empty(0, dtype=np.float32) if te_feat["native_score"] is None else te_feat["native_score"]
        out[f"{arm}_Native"] = (va_nat, te_nat)

    del model
    return out, {"n_params": float(n_params), "n_trainable_params": float(n_trainable), "eff_ema": float(eff_ema)}


__all__ = [
    "ARMS", "BATCH_SIZE", "CrouzeixNonNormalPredictor", "DeterministicMLPPredictor",
    "FluidV3Model", "GalileanParcelEncoder", "HeteroscedasticSphericalPredictor",
    "INFER_BATCH_SIZE", "LR", "LonghornOnlinePredictor", "MAX_PARAMS",
    "MAX_TRAIN_WINDOWS", "NATIVE_ARMS", "RANK_LOSS_WEIGHT", "SingleZCAScorer",
    "SpontaneousStochasticityPredictor", "SUBPARCEL_ARMS", "TRAIN_EPOCHS",
    "TRAIN_PATIENCE", "WINDOW_LEN", "compute_safe_scaler", "fit_and_score_stream",
    "galilean_trailing_parcels", "slice_trailing", "von_neumann_entropy_loss",
    "whitening_defect_loss",
]
