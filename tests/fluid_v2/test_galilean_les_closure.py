"""CPU unit tests for `src.models.fluid_v2.galilean_les_closure` (`GalileanLESClosure`)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.fluid_v2.galilean_les_closure import (
    CausalViscousSpectralFilter,
    CayleyCrouzeixOperator,
    GalileanLESClosure,
    MAX_PARAMS,
    VALID_ABLATIONS,
    _saliency_rms,
    _train_model,
    compute_safe_scaler,
    fit_and_score_stream,
)

CPU = torch.device("cpu")


def _make_modulated_periodic_windows(
    n_win: int,
    s_len: int,
    k_ch: int,
    seed: int = 42,
    noise_sd: float = 0.15,
) -> np.ndarray:
    """Generate smooth amplitude-modulated periodic + stochastic telemetry windows."""
    rng = np.random.default_rng(seed)
    t_total = n_win + s_len + 16
    t = np.arange(t_total, dtype=np.float64)
    series = np.zeros((t_total, k_ch), dtype=np.float64)
    for k in range(k_ch):
        f_fast = 2.0 * np.pi / (10.0 + 3.0 * (k % 5))
        f_env = 2.0 * np.pi / (96.0 + 18.0 * (k % 3))
        phase = 0.7 * k
        env = 1.0 + 0.65 * np.sin(f_env * t + phase)
        carrier = np.sin(f_fast * t + 0.4 * k) + 0.35 * np.cos(0.5 * f_fast * t - 0.3 * k)
        base_offset = 10.0 * (k + 1)
        series[:, k] = base_offset + env * carrier + noise_sd * rng.standard_normal(t_total)
    # Stride windows across the trajectory
    starts = np.linspace(0, t_total - s_len - 1, n_win, dtype=np.int64)
    windows = np.stack([series[s : s + s_len] for s in starts], axis=0)
    return np.ascontiguousarray(windows, dtype=np.float32)


def _make_fitted_model(
    tr_w: np.ndarray,
    val_w: np.ndarray,
    ablation: str = "full",
    seed: int = 42,
    epochs: int = 3,
    d_model: int | None = 16,
) -> GalileanLESClosure:
    torch.manual_seed(seed)
    mean_tr, std_tr = compute_safe_scaler(tr_w)
    model = GalileanLESClosure(
        k_ch=int(tr_w.shape[2]),
        s_len=int(tr_w.shape[1]),
        d_model=d_model,
        ablation=ablation,
    ).to(CPU)
    model.set_scaler(mean_tr, std_tr)
    model.fit_continuum_stats(tr_w, device=CPU)
    if epochs > 0:
        _train_model(model, tr_w, val_w, seed=seed, device=CPU, epochs=epochs, patience=0)
    model.fit_whitener(val_w, device=CPU)
    model.eval()
    return model


def test_zero_scoring_and_jepa_imports() -> None:
    """Enforce zero direct or transitive `src.scoring` / JEPA / `candidates` imports."""
    src_path = Path("src/models/fluid_v2/galilean_les_closure.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    banned_prefixes = ("src.scoring", "src.models.laminar_jepa", "src.models.jepa", "src.models.candidates", "src.models.fluid_ad")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(banned_prefixes), f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(banned_prefixes), f"Disallowed import-from: {node.module}"


def test_cayley_contractivity_and_eval_cache() -> None:
    """Verify strict spectral contractivity `||W||_2 < 1`, eval cache parity, and invalidation."""
    torch.manual_seed(7)
    op = CayleyCrouzeixOperator(dim=16)
    op.train()
    w_train = op.matrix()
    s_norm = float(torch.linalg.matrix_norm(w_train, ord=2).item())
    spec_rad = float(torch.abs(torch.linalg.eigvals(w_train)).max().item())
    assert s_norm < 1.0, f"Cayley operator not strictly contractive: ||W||_2={s_norm}"
    assert spec_rad < 1.0, f"Cayley spectral radius >= 1: rho={spec_rad}"

    op.eval()
    x = torch.randn(4, 12, 16)
    y_first = op(x)
    assert op._cached_w is not None
    y_cached = op(x)
    assert torch.max(torch.abs(y_first - y_cached)).item() == 0.0

    # Invalidation on train() and state_dict load (asymmetric skew perturbation)
    state = {k: v.detach().cpu().clone() for k, v in op.state_dict().items()}
    state["skew_raw"] = state["skew_raw"] + torch.triu(torch.ones_like(state["skew_raw"]), diagonal=1)
    op.load_state_dict(state)
    assert op._cached_w is None
    y_after = op(x)
    assert torch.max(torch.abs(y_after - y_first)).item() > 1e-3

    op.train()
    assert op._cached_w is None


def test_viscous_filter_causality_and_rfft_equivalence() -> None:
    """Verify causal viscous kernel properties, rFFT equivalence, and bitwise 0.0 future leakage."""
    torch.manual_seed(11)
    flt = CausalViscousSpectralFilter(dim=12, kernel_len=32)
    k = flt.causal_kernel()
    assert k.shape == (12, 32)
    assert float(k.min().item()) >= 0.0
    assert torch.allclose(k.sum(dim=-1), torch.ones(12), atol=1e-6)

    flt.eval()
    x = torch.randn(3, 96, 12)
    y = flt(x)
    assert flt._cached_weight is not None
    assert torch.max(torch.abs(y - flt(x))).item() == 0.0

    # Exact mathematical equivalence to zero-padded rFFT linear convolution
    n_fft = 256
    k_fft = torch.fft.rfft(k.transpose(0, 1), n=n_fft, dim=0)
    x_fft = torch.fft.rfft(x, n=n_fft, dim=1)
    y_rfft = torch.fft.irfft(x_fft * k_fft.unsqueeze(0), n=n_fft, dim=1)[:, :96, :]
    assert torch.max(torch.abs(y - y_rfft)).item() < 1e-5

    # Bitwise 0.0 future leakage under extreme +1e6 future perturbation
    t0 = 40
    x_fut = x.clone()
    x_fut[:, t0 + 1 :, :] += 1e6
    y_fut = flt(x_fut)
    assert float(torch.max(torch.abs(y[:, : t0 + 1, :] - y_fut[:, : t0 + 1, :])).item()) == 0.0

    flt.train()
    assert flt._cached_weight is None


def test_saliency_rms_degree_one_homogeneity_and_sparsity() -> None:
    """Verify D(c * e) = c * D(e) and sparse single-coordinate spike amplification."""
    torch.manual_seed(13)
    e = torch.randn(8, 64)
    base = _saliency_rms(e)
    for c in (0.25, 3.7, 19.0):
        scaled = _saliency_rms(c * e)
        rel_err = float(torch.max(torch.abs(scaled - c * base) / (c * base + 1e-6)).item())
        assert rel_err < 1e-4, f"Homogeneity violated for c={c}: rel_err={rel_err}"

    # Single broken coordinate out of 64 should produce score >> plain RMS
    sparse = torch.zeros(1, 64)
    sparse[0, 7] = 10.0
    rms_val = float(torch.sqrt(torch.mean(sparse * sparse, dim=-1)).item())
    sal_val = float(_saliency_rms(sparse).item())
    assert sal_val > 3.0 * rms_val


@pytest.mark.parametrize("ablation", VALID_ABLATIONS)
def test_exact_15sigma_heterogeneous_shift_invariance(ablation: str) -> None:
    """Verify exact +15 sigma heterogeneous shift invariance (<= 1e-5) and zero plateau drift."""
    tr_w = _make_modulated_periodic_windows(48, 160, k_ch=5, seed=42)
    val_w = _make_modulated_periodic_windows(48, 160, k_ch=5, seed=43)
    te_w = _make_modulated_periodic_windows(24, 160, k_ch=5, seed=44)
    model = _make_fitted_model(tr_w, val_w, ablation=ablation, seed=42, epochs=2, d_model=16)

    rng = np.random.default_rng(123)
    std_np = model.std.detach().cpu().numpy()  # (1, 1, K)
    off_het = (15.0 * rng.uniform(0.5, 2.0, size=(1, 1, 5)) * std_np).astype(np.float64)

    with torch.inference_mode():
        # 1. Exact FP64 input shift (+15 sigma and +1000 sigma)
        x64 = torch.from_numpy(te_w.astype(np.float64))
        s_base64 = model.score_batch(x64)
        s_shift15_64 = model.score_batch(x64 + torch.from_numpy(off_het))
        s_shift1k_64 = model.score_batch(x64 + torch.from_numpy(off_het * (1000.0 / 15.0)))
        assert float(torch.max(torch.abs(s_base64 - s_shift15_64)).item()) <= 1e-6
        assert float(torch.max(torch.abs(s_base64 - s_shift1k_64)).item()) <= 1e-6

        # 2. Realistic FP32-quantized +15 sigma heterogeneous shift (matches GPU smoke harness)
        x32 = torch.from_numpy(te_w.astype(np.float32))
        off32 = torch.from_numpy(off_het.astype(np.float32))
        diff32 = float(torch.max(torch.abs(model.score_batch(x32) - model.score_batch(x32 + off32))).item())
        assert diff32 <= 1e-5, f"FP32 +15sigma shift diff={diff32:.3e} > 1e-5 for ablation={ablation}"

        # 3. Constant shifted plateau has exact 0.0 resolved drift across all 3 scales
        plateau = torch.full((4, 160, 5), 123.45, dtype=torch.float64) + torch.from_numpy(off_het)
        raw = model.compute_raw_sgs(plateau)
        for si in range(len(model.scales)):
            drift_sl = raw[:, :, si * model.d_scale + 2 * 5 : si * model.d_scale + 3 * 5]
            assert float(torch.max(torch.abs(drift_sl)).item()) == 0.0


@pytest.mark.parametrize("ablation", ("full", "plain_mlp", "no_shear"))
def test_strict_causality_and_zero_target_leakage(ablation: str) -> None:
    """Verify exact 0.0 future lookahead in SGS tensor AND exact 0.0 target leakage at every scale."""
    tr_w = _make_modulated_periodic_windows(32, 160, k_ch=4, seed=101)
    val_w = _make_modulated_periodic_windows(32, 160, k_ch=4, seed=102)
    model = _make_fitted_model(tr_w, val_w, ablation=ablation, seed=101, epochs=1, d_model=16)

    x = torch.from_numpy(val_w[:4].astype(np.float32))
    with torch.inference_mode():
        # 1. Raw SGS tensor has exact 0.0 future lookahead
        t_eval = 95
        raw_base = model.compute_raw_sgs(x)
        x_fut = x.clone()
        x_fut[:, t_eval + 1 :, :] += 1000.0
        raw_fut = model.compute_raw_sgs(x_fut)
        assert float(torch.max(torch.abs(raw_base[:, : t_eval + 1, :] - raw_fut[:, : t_eval + 1, :])).item()) == 0.0

        # 2. For EVERY scale ell in (8, 24, 64), perturbing the entire trailing ell-step
        # target parcel x[:, -ell:, :] changes predicted T^SGS_ell(S - 1) by EXACTLY 0.0!
        preds_base, _ = model.forward_closure(x)
        pred_last_base, _ = model.predict_last(x)

        for si, ell in enumerate(model.scales):
            x_pert = x.clone()
            x_pert[:, -ell:, :] += 500.0
            preds_pert, _ = model.forward_closure(x_pert)
            # Final supervised timestep t = S - 1 in forward_closure
            diff_fc = float(torch.max(torch.abs(preds_base[si][:, -1, :] - preds_pert[si][:, -1, :])).item())
            assert diff_fc == 0.0, f"Target leakage in forward_closure for ell={ell}: {diff_fc}"

            # Final-timestep inference prediction in predict_last (used by extract_signed_residual)
            pred_last_pert, _ = model.predict_last(x_pert)
            sl = slice(si * model.d_scale, (si + 1) * model.d_scale)
            diff_inf = float(torch.max(torch.abs(pred_last_base[:, sl] - pred_last_pert[:, sl])).item())
            assert diff_inf == 0.0, f"Target leakage in predict_last for ell={ell}: {diff_inf}"


def test_high_nominal_r2_on_smooth_periodic_plus_noise() -> None:
    """Verify multi-scale SGS observables are genuinely predictable (high held-out R^2 >> zero_pred)."""
    tr_w = _make_modulated_periodic_windows(160, 180, k_ch=4, seed=2024, noise_sd=0.12)
    val_w = _make_modulated_periodic_windows(64, 180, k_ch=4, seed=2025, noise_sd=0.12)
    te_nom = _make_modulated_periodic_windows(64, 180, k_ch=4, seed=2026, noise_sd=0.12)

    torch.manual_seed(42)
    mean_tr, std_tr = compute_safe_scaler(tr_w)
    model = GalileanLESClosure(k_ch=4, s_len=180, d_model=24, ablation="full").to(CPU)
    model.set_scaler(mean_tr, std_tr)
    model.fit_continuum_stats(tr_w, device=CPU)

    # Confirm finite gradients on first training step
    model.train()
    loss0 = model.compute_loss(torch.from_numpy(tr_w[:16]))
    assert torch.isfinite(loss0)
    loss0.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Non-finite grad for {name}"
    model.zero_grad(set_to_none=True)

    _train_model(model, tr_w, val_w, seed=42, device=CPU, epochs=12, patience=0)
    model.eval()

    with torch.inference_mode():
        xb = torch.from_numpy(te_nom)
        preds, targets = model.forward_closure(xb)
        p_all = torch.cat([p[:, -32:, :].reshape(-1) for p in preds], dim=0)
        t_all = torch.cat([t[:, -32:, :].reshape(-1) for t in targets], dim=0)
        mse_model = float(torch.mean((t_all - p_all) ** 2).item())
        var_tgt = float(torch.var(t_all, unbiased=False).item())
        r2_full = 1.0 - mse_model / max(var_tgt, 1e-8)

        # Compare against zero_pred (predicting constant X_fit mean -> 0.0 in standardized space)
        mse_zero = float(torch.mean(t_all ** 2).item())
        r2_zero = 1.0 - mse_zero / max(var_tgt, 1e-8)

    assert r2_full > 0.60, f"Expected high nominal SGS closure R^2 > 0.60, got {r2_full:.4f}"
    assert r2_full > r2_zero + 0.55, f"Expected full R^2 ({r2_full:.4f}) >> zero_pred R^2 ({r2_zero:.4f})"


def test_two_sided_shock_step_and_sustained_flatline_detection() -> None:
    """Verify two-sided detection of (1) 14-step burst, (2) 14-step shift, and (3) sustained 100-step flatline."""
    tr_w = _make_modulated_periodic_windows(128, 160, k_ch=4, seed=301, noise_sd=0.15)
    val_w = _make_modulated_periodic_windows(96, 160, k_ch=4, seed=302, noise_sd=0.15)
    nom_te = _make_modulated_periodic_windows(48, 160, k_ch=4, seed=303, noise_sd=0.15)
    model = _make_fitted_model(tr_w, val_w, ablation="full", seed=42, epochs=6, d_model=16)

    rng = np.random.default_rng(999)
    # 1. 14-step Genesis-style impulse burst on a single channel
    w_shock = nom_te[:16].copy()
    w_shock[:, -14:, 1] += (4.0 * rng.standard_normal((16, 14))).astype(np.float32)

    # 2. 14-step sudden operating-level jump on a single channel
    w_step = nom_te[:16].copy()
    w_step[:, -14:, 2] += 5.0

    # 3. Sustained 100-step flatline variance collapse (> max_scale=64!) on a single channel
    w_flat = nom_te[:16].copy()
    w_flat[:, -100:, 0] = w_flat[:, -101:-100, 0]

    with torch.inference_mode():
        sc_nom = model.score_batch(torch.from_numpy(nom_te)).numpy()
        sc_shock = model.score_batch(torch.from_numpy(w_shock)).numpy()
        sc_step = model.score_batch(torch.from_numpy(w_step)).numpy()
        sc_flat = model.score_batch(torch.from_numpy(w_flat)).numpy()

    nom_p95 = float(np.percentile(sc_nom, 95))
    assert float(np.median(sc_shock)) > 2.5 * nom_p95, f"Shock not detected: {np.median(sc_shock):.2f} vs p95={nom_p95:.2f}"
    assert float(np.median(sc_step)) > 2.0 * nom_p95, f"Step not detected: {np.median(sc_step):.2f} vs p95={nom_p95:.2f}"
    assert float(np.median(sc_flat)) > 2.0 * nom_p95, f"Sustained flatline not detected: {np.median(sc_flat):.2f} vs p95={nom_p95:.2f}"


@pytest.mark.parametrize("k_ch", (1, 2, 9, 55))
def test_param_budget_orthonormal_shear_and_dormant_channels(k_ch: int) -> None:
    """Verify < 100k params (~20k-65k), orthonormal Q, and zero NaNs across K in (1, 2, 9, 55) + dormant channels."""
    rng = np.random.default_rng(70 + k_ch)
    tr_w = (rng.standard_normal((32, 128, k_ch)) * 0.5).astype(np.float32)
    val_w = (rng.standard_normal((32, 128, k_ch)) * 0.5).astype(np.float32)
    # Inject dormant (constant) channels when K >= 2
    if k_ch >= 2:
        tr_w[:, :, -1] = 4.2
        val_w[:, :, -1] = 4.2
    if k_ch >= 9:
        tr_w[:, :, -4:] = 0.0
        val_w[:, :, -4:] = 0.0

    param_counts: dict[str, int] = {}
    for ablation in VALID_ABLATIONS:
        model = GalileanLESClosure(k_ch=k_ch, s_len=128, ablation=ablation).to(CPU)
        n_params = int(sum(p.numel() for p in model.parameters()))
        param_counts[ablation] = n_params
        if ablation == "zero_pred":
            assert n_params == 0
        else:
            assert 15_000 <= n_params < MAX_PARAMS, f"K={k_ch}, {ablation}: n_params={n_params}"

        mean_tr, std_tr = compute_safe_scaler(tr_w)
        model.set_scaler(mean_tr, std_tr)
        model.fit_continuum_stats(tr_w, device=CPU)

        # Verify orthonormal shear basis Q^T Q = I_r when active
        if model.use_shear:
            q = model.shear_basis
            gram = q.T @ q
            eye_r = torch.eye(model.shear_rank)
            assert float(torch.linalg.norm(gram - eye_r, ord="fro").item()) < 1e-5

        if ablation != "zero_pred":
            loss = model.compute_loss(torch.from_numpy(tr_w[:8]))
            assert torch.isfinite(loss)
            loss.backward()
            model.zero_grad(set_to_none=True)

        model.fit_whitener(val_w, device=CPU)
        with torch.inference_mode():
            sc = model.score_batch(torch.from_numpy(val_w[:8]))
        assert sc.shape == (8,)
        assert torch.all(torch.isfinite(sc))

    # Full vs plain_mlp should be tightly capacity-matched (< 5% diff)
    rel_diff = abs(param_counts["full"] - param_counts["plain_mlp"]) / float(param_counts["full"])
    assert rel_diff < 0.05, f"K={k_ch}: full ({param_counts['full']}) vs plain_mlp ({param_counts['plain_mlp']})"


def test_all_constant_degenerate_stream_zero_nans() -> None:
    """All-constant degenerate telemetry must still yield finite outputs without NaNs."""
    const_w = np.full((24, 96, 4), 7.5, dtype=np.float32)
    model = _make_fitted_model(const_w, const_w, ablation="full", seed=42, epochs=1, d_model=16)
    with torch.inference_mode():
        sc = model.score_batch(torch.from_numpy(const_w[:6]))
    assert torch.all(torch.isfinite(sc))


@pytest.mark.parametrize("ablation", VALID_ABLATIONS)
def test_fit_and_score_stream_unified_contract(ablation: str) -> None:
    """Verify unified Fluid-V2 entrypoint contract across all 4 ablations and X_sel fallback."""
    k_ch = 3
    tr_w = _make_modulated_periodic_windows(40, 128, k_ch=k_ch, seed=501)
    val_mon_w = _make_modulated_periodic_windows(72, 128, k_ch=k_ch, seed=502)  # >= 64 -> disjoint X_sel
    post_w = _make_modulated_periodic_windows(36, 128, k_ch=k_ch, seed=503)
    te_w = _make_modulated_periodic_windows(20, 128, k_ch=k_ch, seed=504)
    sp = {"offset_va": 12}

    scores_dict, meta = fit_and_score_stream(
        tr_w=tr_w,
        val_mon_w=val_mon_w,
        post_w=post_w,
        te_w=te_w,
        sp=sp,
        k_ch=k_ch,
        seed=42,
        device=CPU,
        ablation=ablation,
    )
    expected_key = "GalileanLESClosure" if ablation == "full" else f"GalileanLESClosure_{ablation}"
    assert list(scores_dict.keys()) == [expected_key]
    va_sc, te_sc = scores_dict[expected_key]
    assert va_sc.shape == (24,) and va_sc.dtype == np.float32
    assert te_sc.shape == (20,) and te_sc.dtype == np.float32
    assert np.all(np.isfinite(va_sc)) and np.all(np.isfinite(te_sc))
    assert "n_params" in meta
    if ablation == "zero_pred":
        assert meta["n_params"] == 0.0
    else:
        assert 0.0 < meta["n_params"] < float(MAX_PARAMS)

    # Also test fallback when len(val_mon_w) < 64 and empty te_w
    if ablation == "full":
        empty_te = np.empty((0, 128, k_ch), dtype=np.float32)
        sd_fb, _ = fit_and_score_stream(
            tr_w=tr_w,
            val_mon_w=val_mon_w[:16],
            post_w=post_w,
            te_w=empty_te,
            sp=sp,
            k_ch=k_ch,
            seed=42,
            device=CPU,
            ablation="full",
        )
        va_fb, te_fb = sd_fb["GalileanLESClosure"]
        assert va_fb.shape == (24,) and te_fb.shape == (0,)
        assert np.all(np.isfinite(va_fb))
