"""Shared utilities for JEPA-family models.

Provides helpers used by all JEPA variants to avoid duplicated lifecycle code
and to support memory-efficient batched covariance fitting from numpy arrays.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn

ArrayLike = Union[np.ndarray, torch.Tensor]


class JEPABase(nn.Module):
    """Mixin/base class centralising shared JEPA lifecycle behaviour.

    Subclasses are expected to:
      * set ``self.context_encoder`` and ``self.target_encoder``
      * set ``self.ema_decay``
      * register ``precision_matrix``, ``residual_mean``, ``precision_fitted``
        buffers (or call :meth:`register_mahalanobis_buffers`)

    This base class provides:
      * :meth:`init_target_encoder` — deep-copy, freeze, eval-mode the target
      * :meth:`train` override keeping the target encoder in eval mode
      * :meth:`update_target_encoder` — EMA parameter + buffer sync
    """

    def init_target_encoder(self, context_encoder: nn.Module) -> nn.Module:
        """Deep-copy *context_encoder*, freeze it, and force eval mode."""
        import copy

        target = copy.deepcopy(context_encoder)
        for p in target.parameters():
            p.requires_grad = False
        target.eval()
        return target

    def register_mahalanobis_buffers(self, dim: int) -> None:
        """Register the standard Mahalanobis precision/mean/fitted buffers."""
        self.register_buffer("precision_matrix", torch.eye(dim))
        self.register_buffer("residual_mean", torch.zeros(dim))
        self.register_buffer("precision_fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("_precision_sqrt_cache", torch.empty(0), persistent=False)
        self._precision_sqrt_key: Optional[tuple[int, torch.device, torch.dtype]] = None

    @torch.no_grad()
    def get_precision_sqrt(self, work_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Return cached symmetric square-root precision Omega^{1/2}, invalidating on precision updates."""
        prec = self.precision_matrix
        target_dtype = (
            (torch.float32 if prec.dtype in (torch.float16, torch.bfloat16) else prec.dtype)
            if work_dtype is None
            else work_dtype
        )
        key = (int(prec._version), prec.device, target_dtype)
        cache = getattr(self, "_precision_sqrt_cache", None)
        if (
            cache is not None
            and cache.numel() > 0
            and getattr(self, "_precision_sqrt_key", None) == key
            and cache.device == prec.device
            and cache.dtype == target_dtype
        ):
            return cache
        omega_sqrt = symmetric_sqrt_precision(prec.to(target_dtype))
        if hasattr(self, "_precision_sqrt_cache"):
            self._precision_sqrt_cache = omega_sqrt
        self._precision_sqrt_key = key
        return omega_sqrt

    def train(self, mode: bool = True) -> "JEPABase":
        """Override train to keep the target encoder strictly in eval mode."""
        super().train(mode)
        if hasattr(self, "target_encoder"):
            self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_target_encoder(self, decay: Optional[float] = None) -> None:
        """EMA update of target encoder parameters and buffers."""
        m = self.ema_decay if decay is None else decay
        for param_q, param_k in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(m).add_((1.0 - m) * param_q.data)
        for buf_q, buf_k in zip(self.context_encoder.buffers(), self.target_encoder.buffers()):
            buf_k.data.copy_(buf_q.data)

    def compute_objective(
        self,
        ctx: torch.Tensor,
        tgt: torch.Tensor,
        config,
        *,
        injector=None,
        full_batch=None,
    ):
        """Compute the training/validation objective for this JEPA variant.

        Subclasses must override this to return ``(total_loss, metrics_dict)``.
        Centralising the objective here lets the trainer dispatch polymorphically
        instead of maintaining a per-class ``isinstance`` chain.

        Args:
            ctx: (B, L_ctx, C) context windows.
            tgt: (B, L_tgt, C) target windows.
            config: ``CSMConfig`` with VICReg weights and other hyperparameters.
            injector: Optional ``ContextualAnomalyInjector`` for NCAD-JEPA.
            full_batch: Optional (B, L_full, C) numpy array for NCAD-JEPA injection.

        Returns:
            Tuple of (total_loss_tensor, metrics_dict).
        """
        raise NotImplementedError(f"{type(self).__name__} must implement compute_objective")


def to_device_tensor(arr: ArrayLike, model: nn.Module, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert a numpy array or tensor to a float tensor on the model's device.

    This enables ``fit_mahalanobis_covariance`` and scoring methods to accept
    numpy arrays directly, avoiding the need for callers to transfer the entire
    dataset to GPU upfront.
    """
    if isinstance(arr, np.ndarray):
        return torch.from_numpy(arr).to(dtype=dtype, device=_model_device(model))
    return arr.to(device=_model_device(model), dtype=dtype)


def carry_forward_missing(x: torch.Tensor, dim: int, *, backfill: bool = False) -> torch.Tensor:
    """Replace NaN/Inf readings with the last finite reading along time axis ``dim``.

    A gap with no earlier reading becomes 0, or the first finite reading when ``backfill`` is
    set. Backfilling looks ahead along ``dim``, so use it only inside a window that is scored
    at its final step. Fully finite inputs are returned as is.
    """
    ok = torch.isfinite(x)
    if bool(ok.all()):
        return x
    shape = [1] * x.ndim
    shape[dim] = x.shape[dim]
    pos = torch.arange(x.shape[dim], device=x.device).view(shape)
    last = torch.where(ok, pos, -1).cummax(dim=dim).values
    if backfill:
        last = torch.where(last < 0, ok.int().argmax(dim=dim, keepdim=True), last)
    filled = x.gather(dim, last.clamp_min(0))
    return torch.where(torch.isfinite(filled) & (last >= 0), filled, torch.zeros_like(x))


def _model_device(model: nn.Module) -> torch.device:
    """Return the device of the first parameter of *model*."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def resolvent_precision(cov: torch.Tensor, u: float = 1e-3) -> torch.Tensor:
    """Compute the resolvent-purified precision tensor (Chapter 6).

    Instead of standard ridge inversion (cov + u*I)^{-1} which amplifies near-zero
    noise eigenvalues up to 1/u, the resolvent operator maps each eigenvalue lambda_i
    to lambda_i / (lambda_i + u)^2.
    For strong signals (lambda >> u), lambda / (lambda + u)^2 -> 1 / lambda (exact whitening).
    For null/noise directions (lambda << u), lambda / (lambda + u)^2 -> lambda / u^2 -> 0.

    This provides bounded operator Bregman divergence and monotonic entropy decay,
    completely preventing threshold collapse on ill-conditioned sensor covariance.
    """
    evals, evecs = torch.linalg.eigh(cov)
    evals_pos = torch.clamp(evals, min=0.0)
    filtered_evals = evals_pos / torch.square(evals_pos + u)
    return evecs @ torch.diag_embed(filtered_evals) @ evecs.transpose(-1, -2)


def symmetric_sqrt_precision(precision: torch.Tensor) -> torch.Tensor:
    """Compute the unique SPSD square-root matrix Omega^{1/2} of a precision matrix Omega."""
    orig_dtype = precision.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    sym = 0.5 * (precision.to(work_dtype) + precision.to(work_dtype).transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    sqrt_evals = torch.sqrt(torch.clamp(evals, min=0.0))
    sqrt_mat = evecs @ torch.diag_embed(sqrt_evals) @ evecs.transpose(-1, -2)
    return sqrt_mat.to(orig_dtype)


def whiten_residuals(
    diff_centered: torch.Tensor,
    precision: torch.Tensor,
    *,
    precision_sqrt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply exact symmetric square-root Mahalanobis whitening: e_white = diff_centered @ Omega^{1/2}.

    Guarantees ||e_white||_2^2 == diff_centered^T Omega diff_centered without clamping negative
    elementwise products to zero, and safely handles mixed-precision (fp16/bf16/fp32/fp64) inputs.
    Pass a cached `precision_sqrt` (from `JEPABase.get_precision_sqrt`) to avoid repeated `eigh`
    decompositions across streaming batches.
    """
    orig_dtype = diff_centered.dtype
    work_dtype = (
        torch.float64
        if (orig_dtype == torch.float64 or precision.dtype == torch.float64)
        else torch.float32
    )
    omega_sqrt = (
        symmetric_sqrt_precision(precision.to(work_dtype))
        if precision_sqrt is None
        else precision_sqrt.to(device=diff_centered.device, dtype=work_dtype)
    )
    return (diff_centered.to(work_dtype) @ omega_sqrt).to(orig_dtype)


@torch.no_grad()
def fit_covariance_batched(
    model: nn.Module,
    context_windows: ArrayLike,
    target_windows: ArrayLike,
    *,
    residual_fn,
    dim: int,
    batch_size: int = 512,
    reg: float = 1e-3,
    method: str = "resolvent",
    precision_buffer: torch.Tensor,
    residual_mean_buffer: torch.Tensor,
    fitted_buffer: torch.Tensor,
) -> None:
    """Fit empirical residual covariance via batched GPU accumulation.

    *residual_fn* receives per-batch context and target tensors (already on the
    model's device) and must return a 2-D residual tensor ``(N_batch, dim)``.

    This avoids materialising the entire residual matrix in GPU memory at once
    by accumulating the covariance sum and count incrementally.
    """
    model.eval()
    n_samples = len(context_windows)
    device = _model_device(model)

    # Incremental covariance accumulation: sum and outer-product sum
    residual_sum = torch.zeros(dim, device=device, dtype=torch.float32)
    outer_sum = torch.zeros((dim, dim), device=device, dtype=torch.float32)
    total_count = 0

    for i in range(0, n_samples, batch_size):
        ctx_b = to_device_tensor(context_windows[i : i + batch_size], model)
        tgt_b = to_device_tensor(target_windows[i : i + batch_size], model)
        residuals = residual_fn(ctx_b, tgt_b).reshape(-1, dim).to(torch.float32)
        residual_sum += residuals.sum(dim=0)
        outer_sum += residuals.T @ residuals
        total_count += residuals.shape[0]

    if total_count == 0:
        raise RuntimeError("Cannot fit covariance from zero samples.")

    mean_res = residual_sum / total_count
    cov = (outer_sum - total_count * torch.outer(mean_res, mean_res)) / max(total_count - 1, 1)

    if method == "resolvent":
        precision = resolvent_precision(cov, u=reg)
    else:
        cov_reg = cov + reg * torch.eye(dim, device=device)
        precision = torch.linalg.pinv(cov_reg)

    residual_mean_buffer.copy_(mean_res)
    precision_buffer.copy_(precision)
    fitted_buffer.copy_(torch.tensor(True, dtype=torch.bool))

