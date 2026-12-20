"""CPU-only mathematical invariant, causality, shift-invariance, and contract tests for KoopmanIMEX."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.fluid_v2.koopman_imex import (
    DEFAULT_D_LAT,
    HORIZONS_DEFAULT,
    PARAM_LIMIT,
    VALID_ABLATIONS,
    KoopmanIMEXModel,
    RidgeShrinkageWhitener,
    StrangIMEXSemigroup,
    _extract_neural_havok,
    _extract_zero_pred_havok,
    compute_safe_scaler,
    fit_and_score_stream,
    resolve_window_split,
)

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parents[2]


def _make_split(
    n_tr: int,
    n_post: int,
    n_te: int,
    k_ch: int,
    seed: int = 42,
    w_len: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    tr_w = rng.normal(0.0, 1.0, size=(n_tr, w_len, k_ch)).astype(np.float32)
    val_mon_w = rng.normal(0.0, 1.0, size=(max(12, n_tr // 3), w_len, k_ch)).astype(np.float32)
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


def test_cayley_unitarity_det_and_strang_semigroup_invariants() -> None:
    torch.manual_seed(7)
    d_lat = 24
    semi = StrangIMEXSemigroup(d_lat=d_lat).to(CPU)
    # Stress with large non-trivial skew weights to verify unconditional SO(d) stability
    with torch.no_grad():
        semi.a_skew.copy_(2.5 * torch.randn(d_lat, d_lat))
    eye = torch.eye(d_lat, device=CPU)

    j_mat = semi.skew_generator()
    assert torch.allclose(j_mat + j_mat.T, torch.zeros_like(j_mat), atol=1e-6)

    for dt in (0.5, 1.0, 4.0, 16.0, 64.0):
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
        assert spec_norm <= 1.0 + 1e-5, f"Phi({h}) non-contractive: ||Phi||_2={spec_norm}"

    # Exact semigroup composition: Phi(16) == Phi(4)^4 and Phi(64) == Phi(16)^4
    phi4 = props[4]
    phi4_pow4 = phi4 @ phi4 @ phi4 @ phi4
    assert torch.allclose(props[16], phi4_pow4, atol=1e-5)
    phi16 = props[16]
    phi16_pow4 = phi16 @ phi16 @ phi16 @ phi16
    assert torch.allclose(props[64], phi16_pow4, atol=1e-5)


def test_cached_vs_uncached_parity_and_invalidation() -> None:
    torch.manual_seed(11)
    model = KoopmanIMEXModel(k_ch=6, ctx_len=192, tgt_len=64, horizons=(4, 16, 64), d_lat=24).to(CPU)
    x = torch.randn(8, 256, 6, device=CPU)

    model.eval()
    assert isinstance(model.propagator, StrangIMEXSemigroup)
    assert model.propagator._phi_cache is None

    with torch.inference_mode():
        uncached_props = model.propagator.compute_propagators_uncached((4, 16, 64))
        feats_first = model.extract_havok_features(x)
        assert model.propagator._phi_cache is not None
        cached_props = model.propagator.get_propagators((4, 16, 64))
        feats_cached = model.extract_havok_features(x)

    for h in (4, 16, 64):
        diff = float((uncached_props[h] - cached_props[h]).abs().max().item())
        assert diff <= 1e-6, f"Cached vs uncached Phi({h}) diff={diff}"
    for key in ("obs", "koop"):
        for a, b in zip(feats_first[key], feats_cached[key]):
            assert float((a - b).abs().max().item()) <= 1e-6

    # Entering train() invalidates cache; weight edit + eval() rebuilds matching fresh uncached
    model.train()
    assert model.propagator._phi_cache is None
    with torch.no_grad():
        model.propagator.a_skew.add_(0.75)
    model.eval()
    with torch.inference_mode():
        fresh_uncached = model.propagator.compute_propagators_uncached((4, 16, 64))
        rebuilt_cached = model.propagator.get_propagators((4, 16, 64))
    for h in (4, 16, 64):
        assert float((fresh_uncached[h] - rebuilt_cached[h]).abs().max().item()) <= 1e-6


@pytest.mark.parametrize("ablation", VALID_ABLATIONS)
def test_exact_15sigma_shift_invariance_all_ablations(ablation: str) -> None:
    rng = np.random.default_rng(19)
    k_ch = 9
    w_len = 256
    tr_w = rng.normal(2.0, 1.5, size=(32, w_len, k_ch)).astype(np.float32)
    te_w = rng.normal(2.0, 1.5, size=(24, w_len, k_ch)).astype(np.float32)
    mean_tr, std_tr = compute_safe_scaler(tr_w)

    # Heterogeneous +15 sigma & -15 sigma additive per-channel shifts (exact G_c(X) = X + 1 c^T)
    signs = np.where(np.arange(k_ch) % 2 == 0, 1.0, -1.0).astype(np.float32).reshape(1, 1, k_ch)
    shift_het = (15.0 * signs * std_tr).astype(np.float32)
    shift_uni = (15.0 * std_tr).astype(np.float32)

    _, ctx_len, tgt_len, horizons = resolve_window_split(w_len)

    if ablation == "zero_pred":
        f_fit = _extract_zero_pred_havok(tr_w, std_tr, ctx_len, tgt_len, horizons)
        f0 = _extract_zero_pred_havok(te_w, std_tr, ctx_len, tgt_len, horizons)
        f_uni = _extract_zero_pred_havok(te_w + shift_uni, std_tr, ctx_len, tgt_len, horizons)
        f_het = _extract_zero_pred_havok(te_w + shift_het, std_tr, ctx_len, tgt_len, horizons)
    else:
        torch.manual_seed(23)
        model = KoopmanIMEXModel(
            k_ch=k_ch, ctx_len=ctx_len, tgt_len=tgt_len, horizons=horizons, d_lat=24, ablation=ablation
        ).to(CPU)
        model.set_scaler(mean_tr, std_tr)
        f_fit = _extract_neural_havok(model, tr_w, CPU)
        f0 = _extract_neural_havok(model, te_w, CPU)
        f_uni = _extract_neural_havok(model, te_w + shift_uni, CPU)
        f_het = _extract_neural_havok(model, te_w + shift_het, CPU)

    for grp in f0:
        for a, b, c in zip(f0[grp], f_uni[grp], f_het[grp]):
            assert float(np.max(np.abs(a - b))) <= 1e-5
            assert float(np.max(np.abs(a - c))) <= 1e-5

    whitener = RidgeShrinkageWhitener().fit(f_fit)
    s0 = whitener.score(f0)
    s_uni = whitener.score(f_uni)
    s_het = whitener.score(f_het)
    assert float(np.max(np.abs(s0 - s_uni))) <= 1e-5
    assert float(np.max(np.abs(s0 - s_het))) <= 1e-5


def test_exact_zero_target_leakage_and_step_causality() -> None:
    torch.manual_seed(29)
    ctx_len, tgt_len = 192, 64
    model = KoopmanIMEXModel(k_ch=5, ctx_len=ctx_len, tgt_len=tgt_len, horizons=(4, 16, 64), d_lat=24).to(CPU)
    model.eval()

    x = torch.randn(6, ctx_len + tgt_len, 5, device=CPU)
    x_tgt_mut = x.clone()
    x_tgt_mut[:, ctx_len:, :] += 50.0

    with torch.inference_mode():
        xc_0 = model.center_causal(x)
        xc_1 = model.center_causal(x_tgt_mut)
        z_0 = model.encode_causal(xc_0)
        z_1 = model.encode_causal(xc_1)
        props = model.propagator.get_propagators((4, 16, 64))

        # Exact 0.0 target leakage into x_ctx, z_ctx, and Phi(Delta)(z_ctx)
        assert float((xc_0[:, :ctx_len, :] - xc_1[:, :ctx_len, :]).abs().max().item()) == 0.0
        assert float((z_0[:, :ctx_len, :] - z_1[:, :ctx_len, :]).abs().max().item()) == 0.0
        for h in (4, 16, 64):
            p0 = model.propagator.propagate(z_0[:, :ctx_len, :], h, props)
            p1 = model.propagator.propagate(z_1[:, :ctx_len, :], h, props)
            assert float((p0 - p1).abs().max().item()) == 0.0

        # Step-wise causality inside target region: perturbing >= t0 leaves z[:, :t0] untouched
        t0 = ctx_len + 17
        x_step_mut = x.clone()
        x_step_mut[:, t0:, :] -= 35.0
        z_step = model.encode_causal(model.center_causal(x_step_mut))
        assert float((z_0[:, :t0, :] - z_step[:, :t0, :]).abs().max().item()) == 0.0


@pytest.mark.parametrize("ablation", ["full", "no_strang_imex", "plain_mlp"])
def test_gradient_flow_all_neural_ablations(ablation: str) -> None:
    torch.manual_seed(31)
    model = KoopmanIMEXModel(
        k_ch=4, ctx_len=96, tgt_len=32, horizons=(4, 16), d_lat=16, ablation=ablation
    ).to(CPU)
    x = torch.randn(8, 128, 4, device=CPU)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model.compute_loss(x)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    opt.zero_grad()
    loss.backward()
    for p_name, p in model.named_parameters():
        assert p.grad is not None, f"{ablation}: missing grad for {p_name}"
        assert torch.isfinite(p.grad).all(), f"{ablation}: non-finite grad for {p_name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"{ablation}: zero grad for {p_name}"
    opt.step()


@pytest.mark.parametrize("k_ch", [1, 2, 9, 55])
def test_zero_nans_param_budget_across_k(k_ch: int) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(24, 60, 30, k_ch=k_ch, seed=40 + k_ch, w_len=128)
    scores, meta = fit_and_score_stream(
        tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU, ablation="full"
    )
    assert 0 < meta["n_params"] < PARAM_LIMIT
    assert list(scores.keys()) == ["KoopmanIMEX"]
    va_sc, te_sc = scores["KoopmanIMEX"]
    assert va_sc.shape == (sp["len_va"],) and va_sc.dtype == np.float32 and np.all(np.isfinite(va_sc))
    assert te_sc.shape == (sp["len_test"],) and te_sc.dtype == np.float32 and np.all(np.isfinite(te_sc))


def test_dormant_channels_no_blowup_and_no_nans() -> None:
    """Half constant-in-train channels must produce zero NaNs and no 20x blowup on tiny blips."""
    rng = np.random.default_rng(77)
    k_ch, w_len = 16, 128
    tr_w = rng.normal(0.0, 1.0, size=(32, w_len, k_ch)).astype(np.float32)
    val_mon_w = rng.normal(0.0, 1.0, size=(16, w_len, k_ch)).astype(np.float32)
    post_w = rng.normal(0.0, 1.0, size=(60, w_len, k_ch)).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(40, w_len, k_ch)).astype(np.float32)

    # First 8 channels strictly dormant in train & nominal post
    tr_w[:, :, :8] = 0.0
    val_mon_w[:, :, :8] = 0.0
    post_w[:, :, :8] = 0.0
    te_w[:, :, :8] = 0.0
    # Tiny 0.02 nuisance blip on window 10..15; real +6.0 fault on window 25..35
    te_w[10:15, -4:, 0] = 0.02
    te_w[25:35, -4:, 0] = 6.0

    sp = {"n_sel_w": 20, "q_start": 20, "q_end": 40, "offset_va": 40, "len_va": 20, "len_test": 40}
    scores, meta = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    assert meta["n_params"] < PARAM_LIMIT
    va_sc, te_sc = scores["KoopmanIMEX"]
    assert np.all(np.isfinite(va_sc)) and np.all(np.isfinite(te_sc))
    nom_med = float(np.median(te_sc[:10]))
    blip_max = float(np.max(te_sc[10:15]))
    fault_med = float(np.median(te_sc[25:35]))
    assert blip_max < 2.5 * max(nom_med, 0.5)
    assert fault_med > 2.5 * max(nom_med, 0.5)


@pytest.mark.parametrize("ablation", VALID_ABLATIONS)
def test_all_ablation_modes_and_strict_block_isolation(ablation: str) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(24, 90, 60, k_ch=4, seed=55, w_len=128)
    scores_0, meta = fit_and_score_stream(
        tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU, ablation=ablation
    )
    expected_key = "KoopmanIMEX" if ablation == "full" else f"KoopmanIMEX_{ablation}"
    assert list(scores_0.keys()) == [expected_key]
    if ablation == "zero_pred":
        assert meta["n_params"] == 0.0
    else:
        assert 0 < meta["n_params"] < PARAM_LIMIT

    # Future test windows must have 0.0 effect on earlier test windows
    te_mut = te_w.copy()
    te_mut[30:] += 20.0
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
    assert np.array_equal(te_0[:30], te_fut[:30])
    assert np.array_equal(va_0[n_cal_w:], va_cal[n_cal_w:])
    assert np.array_equal(te_0, te_cal)


def test_invalid_ablation_and_empty_edges() -> None:
    tr_w, _, post_w, te_w, sp = _make_split(24, 60, 20, k_ch=3, seed=61, w_len=128)
    with pytest.raises(ValueError, match="Unsupported ablation"):
        fit_and_score_stream(tr_w, np.empty((0, 128, 3), dtype=np.float32), post_w, te_w, sp, 3, 42, CPU, "bogus")

    # Empty val_mon_w and empty te_w must succeed cleanly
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
    va_sc, te_sc = scores["KoopmanIMEX"]
    assert va_sc.shape == (sp["len_va"],) and te_sc.shape == (0,)


def _sliding_windows(seq: np.ndarray, w_len: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(seq, w_len, axis=0).transpose(0, 2, 1).copy()


def test_physical_regimes_impulse_over_slow_wave_and_two_sided_flatline() -> None:
    """Verify both 14-step impulse over slow 512-step wave AND sustained two-sided flatline."""
    rng = np.random.default_rng(101)
    k_ch, w_len = 4, 256
    phases = np.linspace(0.0, 1.5, k_ch, dtype=np.float32)[None, :]

    # Regime 1: 14-step impulse riding on a slow 512-step wave
    t_nom = np.arange(900, dtype=np.float32)[:, None]
    nom_slow = (2.0 * np.sin(2.0 * np.pi * t_nom / 512.0 + phases) + 0.08 * rng.normal(size=(900, k_ch))).astype(np.float32)
    nom_w = _sliding_windows(nom_slow, w_len)
    tr_w, val_w, post_w = nom_w[:200:2], nom_w[200:280:2], nom_w[280:520]

    t_te = np.arange(700, dtype=np.float32)[:, None]
    te_slow = (2.0 * np.sin(2.0 * np.pi * t_te / 512.0 + phases) + 0.08 * rng.normal(size=(700, k_ch))).astype(np.float32)
    imp_start = 420
    te_slow[imp_start : imp_start + 14, 0] += 3.5
    te_w = _sliding_windows(te_slow, w_len)
    sp = {"n_sel_w": 80, "q_start": 80, "q_end": 160, "offset_va": 160, "len_va": len(post_w) - 160, "len_test": len(te_w)}

    scores_imp, _ = fit_and_score_stream(tr_w, val_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    _, te_sc_imp = scores_imp["KoopmanIMEX"]
    imp_idx = imp_start - (w_len - 1)
    nom_med = float(np.median(te_sc_imp[: imp_idx - 20]))
    imp_peak = float(np.max(te_sc_imp[imp_idx : imp_idx + 18]))
    assert imp_peak > 3.0 * max(nom_med, 1e-6), f"Missed 14-step impulse: peak={imp_peak}, nom={nom_med}"

    # Regime 2: Two-sided flatline on oscillating periodic telemetry (both onset AND sustained >64 steps)
    nom_osc = (np.sin(2.0 * np.pi * t_nom / 32.0 + phases) + 0.15 * rng.normal(size=(900, k_ch))).astype(np.float32)
    nom_ow = _sliding_windows(nom_osc, w_len)
    tr_o, val_o, post_o = nom_ow[:200:2], nom_ow[200:280:2], nom_ow[280:520]

    te_osc = (np.sin(2.0 * np.pi * t_te / 32.0 + phases) + 0.15 * rng.normal(size=(700, k_ch))).astype(np.float32)
    flat_start = 400
    te_osc[flat_start : flat_start + 180, :] = 0.0
    te_ow = _sliding_windows(te_osc, w_len)
    sp_o = {"n_sel_w": 80, "q_start": 80, "q_end": 160, "offset_va": 160, "len_va": len(post_o) - 160, "len_test": len(te_ow)}

    scores_flat, _ = fit_and_score_stream(tr_o, val_o, post_o, te_ow, sp_o, k_ch=k_ch, seed=42, device=CPU)
    _, te_sc_flat = scores_flat["KoopmanIMEX"]
    flat_idx = flat_start - (w_len - 1)
    nom_o_med = float(np.median(te_sc_flat[: flat_idx - 20]))
    onset_peak = float(np.max(te_sc_flat[flat_idx : flat_idx + 64]))
    sustained_med = float(np.median(te_sc_flat[flat_idx + 80 : flat_idx + 165]))
    assert onset_peak > 2.5 * max(nom_o_med, 1e-6), f"Missed flatline onset: onset={onset_peak}, nom={nom_o_med}"
    assert sustained_med > 1.3 * max(nom_o_med, 1e-6), f"Missed sustained flatline: sust={sustained_med}, nom={nom_o_med}"


def test_zero_src_scoring_imports_and_hygiene() -> None:
    import ast

    mod_path = ROOT / "src" / "models" / "fluid_v2" / "koopman_imex.py"
    src_text = mod_path.read_text(encoding="utf-8")
    assert "src.scoring" not in src_text
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("src.scoring")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("src.scoring")
    assert len(src_text.splitlines()) <= 800

    # Verify parameter counts across full K range with default d_lat=48
    for k_ch in (1, 2, 9, 55):
        m = KoopmanIMEXModel(k_ch=k_ch, ctx_len=192, tgt_len=64, horizons=HORIZONS_DEFAULT, d_lat=DEFAULT_D_LAT)
        n_p = sum(p.numel() for p in m.parameters())
        assert 0 < n_p < PARAM_LIMIT
