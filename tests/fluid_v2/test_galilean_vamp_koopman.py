"""CPU-only mathematical invariant, causality, shift-invariance, and contract tests for GalileanVAMPKoopman."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.fluid_v2.galilean_vamp_koopman import (
    DEFAULT_D_LAT,
    DEFAULT_FILTERS,
    DEFAULT_WIN_LEN,
    DISS_FLOOR,
    HORIZONS_DEFAULT,
    PARAM_LIMIT,
    VALID_ABLATIONS,
    AdaptiveCausalTCNBlock,
    GalileanVAMPKoopman,
    SignedRidgeZCAWhitener,
    StrangIMEXSemigroup,
    _extract_signed_residuals,
    _train_vamp_model,
    compute_safe_scaler,
    fit_and_score_stream,
    resolve_window_config,
    saliency_rms,
    whitening_defect_loss,
)

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parents[2]


def _make_split(
    n_tr: int,
    n_post: int,
    n_te: int,
    k_ch: int,
    seed: int = 42,
    w_len: int = DEFAULT_WIN_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    tr_w = rng.normal(0.0, 1.0, size=(n_tr, w_len, k_ch)).astype(np.float32)
    val_mon_w = rng.normal(0.0, 1.0, size=(max(16, n_tr // 2), w_len, k_ch)).astype(np.float32)
    post_w = rng.normal(0.0, 1.0, size=(n_post, w_len, k_ch)).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(n_te, w_len, k_ch)).astype(np.float32)
    n_sel_w = n_post // 3
    q_end = (2 * n_post) // 3
    sp = {
        "n_sel_w": n_sel_w,
        "q_start": n_sel_w,
        "q_end": q_end,
        "offset_va": q_end,
        "len_va": n_post - q_end,
        "len_test": n_te,
    }
    return tr_w, val_mon_w, post_w, te_w, sp


def test_strang_semigroup_cayley_unitarity_and_exact_composition() -> None:
    torch.manual_seed(7)
    d_lat = 32
    semi = StrangIMEXSemigroup(d_lat=d_lat).to(CPU)
    with torch.no_grad():
        semi.a_skew.copy_(2.2 * torch.randn(d_lat, d_lat))
    eye = torch.eye(d_lat, device=CPU)

    j_mat = semi.skew_generator()
    assert torch.allclose(j_mat + j_mat.T, torch.zeros_like(j_mat), atol=1e-6)

    d_vec = semi.dissipation_diag()
    assert torch.all(d_vec > DISS_FLOOR)

    for dt in (0.5, 1.0, 3.0, 8.0):
        u_mat = semi.cayley_rotation(dt)
        err_l = float((u_mat.T @ u_mat - eye).abs().max().item())
        err_r = float((u_mat @ u_mat.T - eye).abs().max().item())
        det_val = float(torch.linalg.det(u_mat).item())
        assert err_l <= 1e-5, f"U({dt})^T U({dt}) != I (max err={err_l})"
        assert err_r <= 1e-5, f"U({dt}) U({dt})^T != I (max err={err_r})"
        assert abs(det_val - 1.0) <= 1e-5, f"det(U({dt})) = {det_val} != +1"

        r_vec = semi.dissipation_resolvent(dt)
        assert torch.all((r_vec > 0.0) & (r_vec < 1.0))

    props = semi.compute_propagators_uncached(HORIZONS_DEFAULT)
    for h in HORIZONS_DEFAULT:
        spec_norm = float(torch.linalg.matrix_norm(props[h], ord=2).item())
        assert spec_norm < 1.0 + 1e-6, f"Phi({h}) non-contractive: ||Phi||_2={spec_norm}"

    # Exact semigroup composition: Phi(24) = Phi(8)^3 and Phi(64) = Phi(8)^8
    phi8 = props[8]
    phi8_3 = phi8 @ phi8 @ phi8
    phi8_2 = phi8 @ phi8
    phi8_4 = phi8_2 @ phi8_2
    phi8_8 = phi8_4 @ phi8_4
    assert torch.allclose(props[24], phi8_3, atol=1e-5)
    assert torch.allclose(props[64], phi8_8, atol=1e-5)


def test_cached_vs_uncached_parity_and_all_invalidation_hooks() -> None:
    torch.manual_seed(11)
    model = GalileanVAMPKoopman(k_ch=6, s_len=320, c_eff=256, horizons=HORIZONS_DEFAULT, d_lat=32).to(CPU)
    x = torch.randn(8, 320, 6, device=CPU)

    model.eval()
    assert isinstance(model.propagator, StrangIMEXSemigroup)
    assert model.propagator._phi_cache is None

    with torch.inference_mode():
        uncached_props = model.propagator.compute_propagators_uncached(HORIZONS_DEFAULT)
        r_first = model.extract_signed_residuals(x)
        assert model.propagator._phi_cache is not None
        cached_props = model.propagator.get_propagators(HORIZONS_DEFAULT)
        r_cached = model.extract_signed_residuals(x)

    for h in HORIZONS_DEFAULT:
        assert float((uncached_props[h] - cached_props[h]).abs().max().item()) <= 1e-6
    assert float((r_first - r_cached).abs().max().item()) <= 1e-6

    # 1. train() invalidates cache
    model.train()
    assert model.propagator._phi_cache is None
    with torch.no_grad():
        model.propagator.a_skew.add_(0.6)
    model.eval()
    with torch.inference_mode():
        fresh_props = model.propagator.compute_propagators_uncached(HORIZONS_DEFAULT)
        rebuilt_props = model.propagator.get_propagators(HORIZONS_DEFAULT)
    for h in HORIZONS_DEFAULT:
        assert float((fresh_props[h] - rebuilt_props[h]).abs().max().item()) <= 1e-6

    # 2. _apply() invalidates cache
    model.to(CPU)
    assert model.propagator._phi_cache is None
    with torch.inference_mode():
        _ = model.propagator.get_propagators(HORIZONS_DEFAULT)
    assert model.propagator._phi_cache is not None

    # 3. load_state_dict() invalidates cache and reflects loaded weights
    saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    saved["propagator.a_skew"] = saved["propagator.a_skew"] - 1.1
    model.load_state_dict(saved)
    assert model.propagator._phi_cache is None
    with torch.inference_mode():
        post_load_uncached = model.propagator.compute_propagators_uncached(HORIZONS_DEFAULT)
        post_load_cached = model.propagator.get_propagators(HORIZONS_DEFAULT)
    for h in HORIZONS_DEFAULT:
        assert float((post_load_uncached[h] - post_load_cached[h]).abs().max().item()) <= 1e-6


@pytest.mark.parametrize("ablation", ["full", "identity_flow", "plain_mlp", "untrained_rand"])
def test_exact_15sigma_shift_invariance_galilean_ablations(ablation: str) -> None:
    rng = np.random.default_rng(19)
    k_ch, w_len = 9, 320
    tr_w = rng.normal(2.0, 1.5, size=(40, w_len, k_ch)).astype(np.float32)
    val_w = rng.normal(2.0, 1.5, size=(72, w_len, k_ch)).astype(np.float32)
    te_w = rng.normal(2.0, 1.5, size=(24, w_len, k_ch)).astype(np.float32)
    mean_tr, std_tr = compute_safe_scaler(tr_w)

    # Heterogeneous +15 sigma and uniform +15 sigma additive shifts G_c(X) = X + 1 c^T
    signs = np.where(np.arange(k_ch) % 2 == 0, 1.0, -1.0).astype(np.float32).reshape(1, 1, k_ch)
    het_scale = rng.uniform(0.5, 2.0, size=(1, 1, k_ch)).astype(np.float32)
    shift_uni = (15.0 * std_tr).astype(np.float32)
    shift_het = (15.0 * signs * het_scale * std_tr).astype(np.float32)

    s_eff, c_eff, horizons = resolve_window_config(w_len)
    torch.manual_seed(23)
    model = GalileanVAMPKoopman(
        k_ch=k_ch, s_len=s_eff, c_eff=c_eff, horizons=horizons, ablation=ablation
    ).to(CPU)
    model.set_scaler(mean_tr, std_tr)
    if ablation == "full":
        _train_vamp_model(model, tr_w, val_w[:24], seed=23, device=CPU, epochs=2, patience=0)

    # Parcel-level float64 centering invariance <= 1e-6 (using exact float64 shifted tensor)
    x0 = torch.from_numpy(te_w)
    x_f64_shifted = (x0.to(torch.float64) + torch.from_numpy(shift_het).to(torch.float64))
    with torch.inference_mode():
        model.eval()
        c0, t0 = model.center_pairs(x0)
        c1, t1 = model.center_pairs(x_f64_shifted)
        for a, b in zip(c0, c1):
            assert float((a - b).abs().max().item()) <= 1e-6
        for a, b in zip(t0, t1):
            assert float((a - b).abs().max().item()) <= 1e-6

    # End-to-end FP32 residuals & whitened saliency_rms scores <= 1e-5
    r_ref = _extract_signed_residuals(model, val_w, CPU)
    r0 = _extract_signed_residuals(model, te_w, CPU)
    r_uni = _extract_signed_residuals(model, te_w + shift_uni, CPU)
    r_het = _extract_signed_residuals(model, te_w + shift_het, CPU)

    assert float(np.max(np.abs(r0 - r_uni))) <= 1e-5
    assert float(np.max(np.abs(r0 - r_het))) <= 1e-5

    whitener = SignedRidgeZCAWhitener().fit(r_ref)
    s0 = whitener.score(r0)
    s_uni = whitener.score(r_uni)
    s_het = whitener.score(r_het)
    assert float(np.max(np.abs(s0 - s_uni))) <= 1e-5
    assert float(np.max(np.abs(s0 - s_het))) <= 1e-5


def test_uncentered_ablation_fails_15sigma_shift_invariance() -> None:
    """Explicitly prove `ablation='uncentered'` breaks +15 sigma shift invariance."""
    rng = np.random.default_rng(29)
    k_ch, w_len = 6, 320
    tr_w = rng.normal(0.0, 1.0, size=(32, w_len, k_ch)).astype(np.float32)
    val_w = rng.normal(0.0, 1.0, size=(64, w_len, k_ch)).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(20, w_len, k_ch)).astype(np.float32)
    mean_tr, std_tr = compute_safe_scaler(tr_w)
    shift = (15.0 * std_tr).astype(np.float32)

    s_eff, c_eff, horizons = resolve_window_config(w_len)
    torch.manual_seed(31)
    model = GalileanVAMPKoopman(
        k_ch=k_ch, s_len=s_eff, c_eff=c_eff, horizons=horizons, ablation="uncentered"
    ).to(CPU)
    model.set_scaler(mean_tr, std_tr)

    r_ref = _extract_signed_residuals(model, val_w, CPU)
    r0 = _extract_signed_residuals(model, te_w, CPU)
    r_sh = _extract_signed_residuals(model, te_w + shift, CPU)

    whitener = SignedRidgeZCAWhitener().fit(r_ref)
    s0 = whitener.score(r0)
    s_sh = whitener.score(r_sh)
    score_diff = float(np.max(np.abs(s0 - s_sh)))
    assert score_diff > 0.1, f"Expected uncentered ablation to fail +15 sigma invariance, got diff={score_diff}"


def test_exact_zero_target_leakage_and_step_causality() -> None:
    torch.manual_seed(37)
    s_len, c_eff = 320, 256
    model = GalileanVAMPKoopman(k_ch=5, s_len=s_len, c_eff=c_eff, horizons=HORIZONS_DEFAULT).to(CPU)
    model.eval()
    x = torch.randn(6, s_len, 5, device=CPU)

    with torch.inference_mode():
        ctxs_0, _ = model.center_pairs(x)
        z_ctxs_0, z_hats_0, _ = model.encode_and_predict(x)

        # Mutating each horizon's target region [s_len - h, s_len) has EXACT 0.0 effect on ctx_h, z_ctx_h, z_hat_h
        for hi, h in enumerate(HORIZONS_DEFAULT):
            x_mut = x.clone()
            x_mut[:, s_len - h :, :] += 50.0
            ctxs_m, _ = model.center_pairs(x_mut)
            z_ctxs_m, z_hats_m, _ = model.encode_and_predict(x_mut)
            assert float((ctxs_0[hi] - ctxs_m[hi]).abs().max().item()) == 0.0
            assert float((z_ctxs_0[hi] - z_ctxs_m[hi]).abs().max().item()) == 0.0
            assert float((z_hats_0[hi] - z_hats_m[hi]).abs().max().item()) == 0.0

        # Mutating the immediate trailing 8 steps leaves ALL 3 context latents & predictions EXACTLY unchanged
        x_tail = x.clone()
        x_tail[:, -8:, :] -= 40.0
        z_ctxs_t, z_hats_t, _ = model.encode_and_predict(x_tail)
        for hi in range(len(HORIZONS_DEFAULT)):
            assert float((z_ctxs_0[hi] - z_ctxs_t[hi]).abs().max().item()) == 0.0
            assert float((z_hats_0[hi] - z_hats_t[hi]).abs().max().item()) == 0.0

        # Step-wise causality of AdaptiveCausalTCNBlock across short (L=8) and long (L=64) parcels
        for seq_len in (8, 24, 64):
            blk = AdaptiveCausalTCNBlock(channels=16, kernel_size=3, dilation=4).to(CPU).eval()
            t0 = seq_len // 2
            h_in = torch.randn(4, 16, seq_len, device=CPU)
            h_mut = h_in.clone()
            h_mut[:, :, t0:] += 30.0
            y0 = blk(h_in)
            y1 = blk(h_mut)
            assert float((y0[:, :, :t0] - y1[:, :, :t0]).abs().max().item()) == 0.0


@pytest.mark.parametrize("ablation", ["full", "identity_flow", "plain_mlp", "uncentered"])
def test_finite_gradients_and_running_centroid_train_only_on_ctx(ablation: str) -> None:
    torch.manual_seed(41)
    model = GalileanVAMPKoopman(k_ch=4, s_len=128, c_eff=64, horizons=HORIZONS_DEFAULT, ablation=ablation).to(CPU)
    x = torch.randn(16, 128, 4, device=CPU)

    assert not bool(model.encoder.has_centroid.item())
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model.compute_loss(x)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert bool(model.encoder.has_centroid.item())

    centroid_after_train = model.encoder.running_centroid.detach().clone()
    opt.zero_grad()
    loss.backward()
    for p_name, p in model.named_parameters():
        assert p.grad is not None, f"{ablation}: missing grad for {p_name}"
        assert torch.isfinite(p.grad).all(), f"{ablation}: non-finite grad for {p_name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"{ablation}: zero grad for {p_name}"
    opt.step()

    # eval() and val_loss() must NEVER mutate running_centroid
    model.eval()
    with torch.inference_mode():
        _ = model.val_loss(x + 3.0)
        _ = model.extract_signed_residuals(x - 3.0)
    assert torch.equal(model.encoder.running_centroid, centroid_after_train)


def test_vamp_whitening_defect_and_saliency_rms_homogeneity() -> None:
    # Exact orthonormal columns have zero whitening defect; collapsed constant has defect == 1.0
    q_mat, _ = torch.linalg.qr(torch.randn(64, 16))
    z_orth = q_mat * np.sqrt(63.0)
    z_orth = z_orth - z_orth.mean(dim=0, keepdim=True)
    # Re-orthonormalize after centering
    u, _, _ = torch.linalg.svd(z_orth, full_matrices=False)
    z_unit = u * np.sqrt(63.0)
    assert float(whitening_defect_loss(z_unit).item()) <= 1e-5

    z_const = torch.ones(32, 16)
    assert abs(float(whitening_defect_loss(z_const).item()) - 1.0) <= 1e-5

    # Degree-1 scale homogeneity: saliency_rms(c * e) == c * saliency_rms(e)
    rng = np.random.default_rng(7)
    e = rng.normal(0.0, 1.0, size=(32, 96)).astype(np.float32)
    s1 = saliency_rms(e)
    for scale in (0.25, 3.5, 12.0):
        sc = saliency_rms(scale * e)
        rel_err = float(np.max(np.abs(sc - scale * s1) / np.maximum(scale * s1, 1e-6)))
        assert rel_err <= 1e-4, f"Homogeneity violated at scale={scale}: rel_err={rel_err}"


@pytest.mark.parametrize("k_ch", [1, 2, 9, 55])
def test_zero_nans_and_param_budget_across_k(k_ch: int) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(32, 90, 30, k_ch=k_ch, seed=40 + k_ch, w_len=128)
    scores, meta = fit_and_score_stream(
        tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU, ablation="full"
    )
    assert 0 < meta["n_params"] < PARAM_LIMIT
    assert list(scores.keys()) == ["GalileanVAMPKoopman"]
    va_sc, te_sc = scores["GalileanVAMPKoopman"]
    assert va_sc.shape == (sp["len_va"],) and va_sc.dtype == np.float32 and np.all(np.isfinite(va_sc))
    assert te_sc.shape == (sp["len_test"],) and te_sc.dtype == np.float32 and np.all(np.isfinite(te_sc))


def test_dormant_channels_zero_nans_and_no_blip_blowup() -> None:
    """Half dormant-in-train channels must produce zero NaNs and resist tiny nuisance blips."""
    rng = np.random.default_rng(77)
    k_ch, w_len = 16, 128

    def _make_dormant_windows(n_w: int) -> np.ndarray:
        seq = np.zeros((n_w + w_len, k_ch), dtype=np.float32)
        t = np.arange(n_w + w_len, dtype=np.float32)[:, None]
        ph = np.linspace(0.0, 2.0, k_ch - 8, dtype=np.float32)[None, :]
        seq[:, 8:] = np.sin(2.0 * np.pi * t / 40.0 + ph) + 0.15 * rng.normal(size=(n_w + w_len, k_ch - 8))
        return _sliding_windows(seq, w_len)[:n_w]

    tr_w = _make_dormant_windows(64)
    val_mon_w = _make_dormant_windows(72)
    post_w = _make_dormant_windows(90)
    te_w = _make_dormant_windows(40)
    te_w[10:15, -8:, 0] = 0.02
    te_w[25:35, -8:, 0] = 6.0

    sp = {"n_sel_w": 30, "q_start": 30, "q_end": 60, "offset_va": 60, "len_va": 30, "len_test": 40}
    scores, meta = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    assert meta["n_params"] < PARAM_LIMIT
    va_sc, te_sc = scores["GalileanVAMPKoopman"]
    assert np.all(np.isfinite(va_sc)) and np.all(np.isfinite(te_sc))
    nom_med = float(np.median(te_sc[:10]))
    blip_max = float(np.max(te_sc[10:15]))
    fault_med = float(np.median(te_sc[25:35]))
    assert blip_max < 2.0 * max(nom_med, 0.5)
    assert fault_med > 2.5 * max(nom_med, 0.5)


@pytest.mark.parametrize("ablation", VALID_ABLATIONS)
def test_all_five_ablations_and_strict_block_isolation(ablation: str) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(32, 90, 50, k_ch=4, seed=55, w_len=128)
    scores_0, meta = fit_and_score_stream(
        tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU, ablation=ablation
    )
    expected_key = "GalileanVAMPKoopman" if ablation == "full" else f"GalileanVAMPKoopman_{ablation}"
    assert list(scores_0.keys()) == [expected_key]
    assert 0 < meta["n_params"] < PARAM_LIMIT

    # Future test windows must have 0.0 effect on earlier test windows
    te_mut = te_w.copy()
    te_mut[25:] += 20.0
    scores_fut, _ = fit_and_score_stream(
        tr_w, val_mon_w, post_w, te_mut, sp, k_ch=4, seed=42, device=CPU, ablation=ablation
    )
    # X_cal perturbation must have 0.0 effect on X_hold and X_test
    post_mut = post_w.copy()
    n_cal_w = sp["len_va"] // 2
    post_mut[sp["offset_va"] : sp["offset_va"] + n_cal_w] += 25.0
    scores_cal, _ = fit_and_score_stream(
        tr_w, val_mon_w, post_mut, te_w, sp, k_ch=4, seed=42, device=CPU, ablation=ablation
    )

    va_0, te_0 = scores_0[expected_key]
    _, te_fut = scores_fut[expected_key]
    va_cal, te_cal = scores_cal[expected_key]
    assert np.all(np.isfinite(va_0)) and np.all(np.isfinite(te_0))
    assert np.array_equal(te_0[:25], te_fut[:25])
    assert np.array_equal(va_0[n_cal_w:], va_cal[n_cal_w:])
    assert np.array_equal(te_0, te_cal)


def test_invalid_ablation_and_empty_edges() -> None:
    tr_w, _, post_w, te_w, sp = _make_split(24, 60, 20, k_ch=3, seed=61, w_len=128)
    with pytest.raises(ValueError, match="Unsupported ablation"):
        fit_and_score_stream(tr_w, np.empty((0, 128, 3), dtype=np.float32), post_w, te_w, sp, 3, 42, CPU, "bogus")

    sp_empty = dict(sp, len_test=0)
    scores, _ = fit_and_score_stream(
        tr_w,
        np.empty((0, 128, 3), dtype=np.float32),
        post_w,
        np.empty((0, 128, 3), dtype=np.float32),
        sp_empty,
        k_ch=3,
        seed=42,
        device=CPU,
        ablation="full",
    )
    va_sc, te_sc = scores["GalileanVAMPKoopman"]
    assert va_sc.shape == (sp["len_va"],) and te_sc.shape == (0,)


def _sliding_windows(seq: np.ndarray, w_len: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(seq, w_len, axis=0).transpose(0, 2, 1).copy()


def test_14step_impulse_zero_delay_and_sustained_flatline_sensitivity() -> None:
    """Verify immediate 14-step impulse sensitivity (zero prefix lag) AND sustained flatline detection."""
    rng = np.random.default_rng(101)
    k_ch, w_len = 4, 320
    phases = np.linspace(0.0, 1.5, k_ch, dtype=np.float32)[None, :]

    # Regime 1: 14-step impulse riding on a slow 512-step wave (mimics Genesis:default)
    t_nom = np.arange(1800, dtype=np.float32)[:, None]
    nom_slow = (2.0 * np.sin(2.0 * np.pi * t_nom / 512.0 + phases) + 0.08 * rng.normal(size=(1800, k_ch))).astype(
        np.float32
    )
    nom_w = _sliding_windows(nom_slow, w_len)
    tr_w, val_w, post_w = nom_w[:600:6], nom_w[600:1200:4], nom_w[1200:1460]

    t_te = np.arange(800, dtype=np.float32)[:, None]
    te_slow = (2.0 * np.sin(2.0 * np.pi * t_te / 512.0 + phases) + 0.08 * rng.normal(size=(800, k_ch))).astype(
        np.float32
    )
    imp_start = 500
    te_slow[imp_start : imp_start + 14, 0] += 3.5
    te_w = _sliding_windows(te_slow, w_len)
    sp = {
        "n_sel_w": 80,
        "q_start": 80,
        "q_end": 160,
        "offset_va": 160,
        "len_va": len(post_w) - 160,
        "len_test": len(te_w),
    }

    scores_imp, _ = fit_and_score_stream(tr_w, val_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    _, te_sc_imp = scores_imp["GalileanVAMPKoopman"]
    imp_idx = imp_start - (w_len - 1)
    nom_med = float(np.median(te_sc_imp[: imp_idx - 20]))
    # Immediate detection within the 14-step impulse itself (no 48-step prefix lag!)
    immediate_peak = float(np.max(te_sc_imp[imp_idx : imp_idx + 14]))
    assert immediate_peak > 3.0 * max(nom_med, 1e-6), f"Missed 14-step impulse: peak={immediate_peak}, nom={nom_med}"

    # Regime 2: Sustained flatline (> 64 steps) on oscillating periodic telemetry
    t_osc = np.arange(1100, dtype=np.float32)[:, None]
    nom_osc = (np.sin(2.0 * np.pi * t_osc / 32.0 + phases) + 0.15 * rng.normal(size=(1100, k_ch))).astype(np.float32)
    nom_ow = _sliding_windows(nom_osc, w_len)
    tr_o, val_o, post_o = nom_ow[:320:4], nom_ow[320:460:2], nom_ow[460:720]

    te_osc = (np.sin(2.0 * np.pi * t_te / 32.0 + phases) + 0.15 * rng.normal(size=(800, k_ch))).astype(np.float32)
    flat_start = 460
    te_osc[flat_start : flat_start + 180, :] = 0.0
    te_ow = _sliding_windows(te_osc, w_len)
    sp_o = {
        "n_sel_w": 80,
        "q_start": 80,
        "q_end": 160,
        "offset_va": 160,
        "len_va": len(post_o) - 160,
        "len_test": len(te_ow),
    }

    scores_flat, _ = fit_and_score_stream(tr_o, val_o, post_o, te_ow, sp_o, k_ch=k_ch, seed=42, device=CPU)
    _, te_sc_flat = scores_flat["GalileanVAMPKoopman"]
    flat_idx = flat_start - (w_len - 1)
    nom_o_med = float(np.median(te_sc_flat[: flat_idx - 20]))
    onset_peak = float(np.max(te_sc_flat[flat_idx : flat_idx + 64]))
    sustained_med = float(np.median(te_sc_flat[flat_idx + 80 : flat_idx + 165]))
    assert onset_peak > 2.5 * max(nom_o_med, 1e-6), f"Missed flatline onset: onset={onset_peak}, nom={nom_o_med}"
    assert sustained_med > 1.5 * max(nom_o_med, 1e-6), f"Missed sustained flatline: sust={sustained_med}, nom={nom_o_med}"


def test_hygiene_zero_forbidden_imports_loc_and_param_counts() -> None:
    mod_path = ROOT / "src" / "models" / "fluid_v2" / "galilean_vamp_koopman.py"
    test_path = Path(__file__).resolve()
    src_text = mod_path.read_text(encoding="utf-8")
    assert "src.scoring" not in src_text
    assert "laminar_jepa" not in src_text

    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("src.scoring")
                assert "laminar_jepa" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("src.scoring")
            assert "laminar_jepa" not in mod

    assert len(src_text.splitlines()) <= 800
    assert len(test_path.read_text(encoding="utf-8").splitlines()) <= 800

    for ablation in VALID_ABLATIONS:
        for k_ch in (1, 2, 9, 55, 100):
            m = GalileanVAMPKoopman(
                k_ch=k_ch,
                s_len=DEFAULT_WIN_LEN,
                c_eff=256,
                horizons=HORIZONS_DEFAULT,
                d_lat=DEFAULT_D_LAT,
                filters=DEFAULT_FILTERS,
                ablation=ablation,
            )
            n_p = sum(p.numel() for p in m.parameters())
            assert 0 < n_p < PARAM_LIMIT, f"{ablation} K={k_ch}: n_params={n_p} >= {PARAM_LIMIT}"
