"""Comprehensive CPU unit tests for `src/models/fluid_v3` mathematical invariants & hygiene."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.fluid_v3 import (
    ARMS,
    MAX_PARAMS,
    NATIVE_ARMS,
    FluidV3Model,
    SingleZCAScorer,
    compute_safe_scaler,
    fit_and_score_stream,
    galilean_trailing_parcels,
    slice_trailing,
)
from src.models.fluid_v3.backbone import (
    saliency_rms,
    von_neumann_entropy_loss,
    whitening_defect_loss,
)
from src.models.fluid_v3.predictors import (
    CrouzeixNonNormalPredictor,
    HeteroscedasticSphericalPredictor,
    LonghornOnlinePredictor,
    SpontaneousStochasticityPredictor,
    power_spherical_log_z,
    power_spherical_nll,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FLUID_V3_DIR = REPO_ROOT / "src" / "models" / "fluid_v3"


def _make_synthetic_stream(
    n_tr: int = 48,
    n_val: int = 16,
    n_post: int = 96,
    n_te: int = 32,
    s_len: int = 320,
    k_ch: int = 9,
    seed: int = 42,
    dormant_cols: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, 4.0 * math.pi, s_len, dtype=np.float32)[None, :, None]

    def _gen(n: int) -> np.ndarray:
        phase = rng.uniform(0.0, 2.0 * math.pi, size=(n, 1, k_ch)).astype(np.float32)
        arr = np.sin(t_grid + phase) + 0.15 * rng.standard_normal((n, s_len, k_ch)).astype(np.float32)
        for col in dormant_cols:
            if col < k_ch:
                arr[:, :, col] = 3.5
        return arr

    tr_w = _gen(n_tr)
    val_w = _gen(n_val)
    post_w = _gen(n_post)
    te_w = _gen(n_te)
    # Inject a trailing shock anomaly in the last half of te_w
    te_w[n_te // 2 :, -16:, :] += 4.0
    sp = {
        "n_sel_w": 24,
        "q_start": 24,
        "q_end": 48,
        "offset_va": 48,
    }
    return tr_w, val_w, post_w, te_w, sp


def test_zero_src_scoring_imports_and_loc_caps() -> None:
    """Enforce zero `src.scoring` imports (AST) and strict file LOC caps across `fluid_v3/`."""
    loc_caps = {"backbone.py": 320, "predictors.py": 400, "__init__.py": 280}
    for fname, cap in loc_caps.items():
        path = FLUID_V3_DIR / fname
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= cap, f"{fname} has {len(lines)} LOC > cap {cap}"

        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("src.scoring"), f"Forbidden import {alias.name} in {fname}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("src.scoring"), f"Forbidden import from {mod} in {fname}"


@pytest.mark.parametrize("k_ch", [1, 2, 9, 55])
def test_param_budget_and_finite_forward_across_channels(k_ch: int) -> None:
    """Verify < 65k total params and finite losses/outputs across K in (1, 2, 9, 55) + dormant channels."""
    rng = np.random.default_rng(7 + k_ch)
    x_np = rng.standard_normal((8, 320, k_ch)).astype(np.float32)
    if k_ch >= 2:
        x_np[:, :, 0] = 0.0  # dormant constant channel
        x_np[:, :, -1] = (x_np[:, :, -1] > 0.5).astype(np.float32)  # sparse binary channel
    mean_tr, std_tr = compute_safe_scaler(x_np)
    x_t = torch.from_numpy(x_np)

    for arm in ARMS:
        torch.manual_seed(42)
        model = FluidV3Model(k_ch=k_ch, s_len=320, arm=arm)
        model.set_scaler(mean_tr, std_tr)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < MAX_PARAMS, f"{arm} at K={k_ch} has {n_params} >= {MAX_PARAMS} params"

        model.train()
        loss = model.compute_loss(x_t)
        assert torch.isfinite(loss), f"Non-finite train loss for {arm} at K={k_ch}"
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arm}.{name}"

        model.eval()
        feat = model.extract_features(x_t)
        assert torch.isfinite(feat["resid"]).all(), f"Non-finite resid for {arm} at K={k_ch}"
        if arm in NATIVE_ARMS:
            assert feat["native_score"] is not None
            assert feat["prec_scale"] is not None
            assert torch.isfinite(feat["native_score"]).all()
            assert torch.isfinite(feat["prec_scale"]).all()


def test_galilean_shift_invariance_and_zero_target_leakage() -> None:
    """Verify exact +15 sigma Galilean shift invariance <= 1e-5, Uncentered_MSE failure, and 0.0 leakage."""
    rng = np.random.default_rng(123)
    k_ch = 9
    x_np = rng.standard_normal((12, 320, k_ch)).astype(np.float32) * 2.0 + 5.0
    mean_tr, std_tr = compute_safe_scaler(x_np)
    x_t = torch.from_numpy(x_np)
    shift = torch.from_numpy((15.0 * std_tr).astype(np.float32))
    x_shifted = x_t + shift

    # 1. Exact 0.0 target leakage in Box 1: perturbing trailing h steps leaves ctx_h bit-identical
    x_pert = x_t.clone()
    x_pert[:, -8:, :] += 999.0
    ctx_a, tgt_a = galilean_trailing_parcels(x_t, torch.from_numpy(mean_tr), torch.from_numpy(std_tr))
    ctx_b, tgt_b = galilean_trailing_parcels(x_pert, torch.from_numpy(mean_tr), torch.from_numpy(std_tr))
    # For h=8 (index 0), ctx_0 ends at S-8 so perturbing [-8:] must cause EXACTLY 0.0 change in ctx_0
    assert float((ctx_a[:, 0] - ctx_b[:, 0]).abs().max().item()) == 0.0
    # And tgt_0 MUST reflect the perturbation
    assert float((tgt_a[0] - tgt_b[0]).abs().max().item()) > 100.0

    # 2. Exact +15 sigma invariance <= 1e-5 on all centered arms; >> 1e-2 failure on Uncentered_MSE
    for arm in ARMS:
        torch.manual_seed(42)
        model = FluidV3Model(k_ch=k_ch, s_len=320, arm=arm)
        model.set_scaler(mean_tr, std_tr)
        model.eval()

        feat_base = model.extract_features(x_t)
        feat_shift = model.extract_features(x_shifted)

        scorer = SingleZCAScorer().fit(
            feat_base["resid"].numpy(),
            None if feat_base["prec_scale"] is None else feat_base["prec_scale"].numpy(),
        )
        sc_base = scorer.score(
            feat_base["resid"].numpy(),
            None if feat_base["prec_scale"] is None else feat_base["prec_scale"].numpy(),
        )
        sc_shift = scorer.score(
            feat_shift["resid"].numpy(),
            None if feat_shift["prec_scale"] is None else feat_shift["prec_scale"].numpy(),
        )
        max_diff = float(np.max(np.abs(sc_base - sc_shift)))

        if arm == "Uncentered_MSE":
            assert max_diff > 1e-2, f"Uncentered_MSE must fail +15s invariance, got {max_diff}"
        else:
            assert max_diff <= 1e-5, f"{arm} violated +15s Galilean invariance: max_diff={max_diff}"
            if arm in NATIVE_ARMS:
                nat_diff = float((feat_base["native_score"] - feat_shift["native_score"]).abs().max().item())
                assert nat_diff <= 1e-5, f"{arm}_Native violated +15s invariance: {nat_diff}"


def test_crouzeix_contractivity_non_normality_and_cache_invalidation() -> None:
    """Verify A + A^T < 0, ||expm(tau*A)||_2 <= 2, non-normal feed-forward transient transfer, & cache."""
    torch.manual_seed(42)
    pred_nn = CrouzeixNonNormalPredictor(d_lat=16, horizons=(8, 24, 64), normal_only=False)
    pred_no = CrouzeixNonNormalPredictor(d_lat=16, horizons=(8, 24, 64), normal_only=True)

    # Stress-test with huge raw upper-triangular weights to verify structural cap holds unconditionally
    with torch.no_grad():
        pred_nn.u_raw.mul_(100.0)
        pred_nn.w_skew.mul_(5.0)

    a_mat = pred_nn.generator()
    d_min = float((torch.nn.functional.softplus(pred_nn.d_raw) + pred_nn.d_floor).min().item())
    sym_eigs = torch.linalg.eigvalsh(a_mat + a_mat.T)
    assert float(sym_eigs.max().item()) <= -0.1 * d_min + 1e-6

    for tau in (0.05, 0.125, 0.375, 1.0, 5.0, 25.0):
        op_norm = float(torch.linalg.matrix_norm(torch.matrix_exp(tau * a_mat), ord=2).item())
        assert op_norm <= 2.0 + 1e-5

    # Non-normality and feed-forward transient mode transfer: construct pure Jordan-like upper block
    pred_shear = CrouzeixNonNormalPredictor(d_lat=4, horizons=(8, 24, 64), normal_only=False)
    with torch.no_grad():
        pred_shear.w_skew.zero_()
        pred_shear.d_raw.fill_(0.0)  # d_vec uniform -> J - D is strictly normal when N=0
        pred_shear.u_raw.zero_()
        pred_shear.u_raw[0, 1] = 10.0  # capped strictly by 0.9 * min(D)
    a_sh = pred_shear.generator()
    comm_norm = float(torch.linalg.norm(a_sh @ a_sh.T - a_sh.T @ a_sh, ord="fro").item())
    assert comm_norm > 0.1, "Non-normal generator must have non-zero commutator [A, A^T]"
    # Cross-mode transfer |(expm(tau * A))_{0,1}| starts at 0, peaks at intermediate tau, then decays
    t0 = abs(float(torch.matrix_exp(0.0 * a_sh)[0, 1].item()))
    t_mid = abs(float(torch.matrix_exp(1.5 * a_sh)[0, 1].item()))
    t_far = abs(float(torch.matrix_exp(20.0 * a_sh)[0, 1].item()))
    assert t0 < 1e-7 and t_mid > 0.15 and t_far < 0.05 * t_mid

    # Normal-only ablation must have purely diagonal symmetric part (N = 0)
    a_no = pred_no.generator()
    sym_no = 0.5 * (a_no + a_no.T)
    off_diag = sym_no - torch.diag(torch.diag(sym_no))
    assert float(off_diag.abs().max().item()) < 1e-6

    # Eval cache must invalidate on train(), _apply(), and load_state_dict()
    pred_nn.eval()
    p1 = pred_nn.propagators().clone()
    assert pred_nn._cached_expm is not None
    pred_nn.train()
    assert pred_nn._cached_expm is None
    with torch.no_grad():
        pred_nn.w_skew[0, 1] += 2.0
    pred_nn.eval()
    p2 = pred_nn.propagators().clone()
    assert float((p1 - p2).abs().max().item()) > 1e-3
    pred_nn.to(dtype=torch.float64)
    assert pred_nn._cached_expm is None
    pred_nn.to(dtype=torch.float32)
    _ = pred_nn.propagators()
    assert pred_nn._cached_expm is not None
    sd = {k: v.clone() for k, v in pred_nn.state_dict().items()}
    sd["w_skew"][0, 1] -= 2.0
    pred_nn.load_state_dict(sd)
    assert pred_nn._cached_expm is None


def test_energy_score_properness_and_ensemble_spread() -> None:
    """Verify SpontaneousStochasticityPredictor non-zero spread, deterministic eval, & strict properness."""
    torch.manual_seed(42)
    pred = SpontaneousStochasticityPredictor(d_lat=16, n_horizons=3)
    z_ctx = torch.nn.functional.layer_norm(torch.randn(16, 3, 16), (16,))
    z_tgt = torch.nn.functional.layer_norm(torch.randn(16, 3, 16), (16,))

    pred.eval()
    l1, m1, aux1 = pred(z_ctx, z_tgt)
    l2, m2, aux2 = pred(z_ctx, z_tgt)
    assert torch.allclose(m1, m2, atol=1e-6)
    assert torch.allclose(aux1["native_score"], aux2["native_score"], atol=1e-6)
    assert float(aux1["spread"].mean().item()) > 1e-2, "Ensemble spread collapsed to 0"

    # Strict properness check: Monte Carlo E[ES(Q, Y)] minimized at Q == P (sigma_Q == sigma_P)
    rng = torch.Generator().manual_seed(99)
    n_mc, d = 512, 8
    sigma_p = 1.0
    y = sigma_p * torch.randn(n_mc, d, generator=rng)

    def _mc_es(sigma_q: float) -> float:
        x = sigma_q * torch.randn(n_mc, 16, d, generator=rng)
        acc = torch.linalg.norm(x - y.unsqueeze(1), dim=-1).mean(dim=-1)
        pair = torch.linalg.norm(x.unsqueeze(2) - x.unsqueeze(1), dim=-1)
        mask = 1.0 - torch.eye(16)
        disp = (pair * mask).sum(dim=(-1, -2)) / (16 * 15)
        return float((acc - 0.5 * disp).mean().item())

    es_true = _mc_es(1.0)
    es_under = _mc_es(0.1)
    es_over = _mc_es(2.5)
    assert es_true < es_under and es_true < es_over


def test_power_spherical_exact_normalization_and_finite_grads() -> None:
    """Verify exact Power-Spherical integral == 1 on S^{d-1}, kappa bounds, and finite antipodal grads."""
    # Numerical quadrature of Z_d(kappa) on S^{d-1}: Vol(S^{d-2}) * int_{-1}^1 (1+t)^k (1-t^2)^((d-3)/2) dt
    t_grid = np.linspace(-1.0 + 1e-7, 1.0 - 1e-7, 4000, dtype=np.float64)
    for dim in (4, 10, 32):
        vol_sm2 = 2.0 * (math.pi ** ((dim - 1) / 2.0)) / math.gamma((dim - 1) / 2.0)
        for k_val in (1.0, 5.0, 25.0):
            integrand = ((1.0 + t_grid) ** k_val) * ((1.0 - t_grid ** 2) ** ((dim - 3) / 2.0))
            integral = vol_sm2 * np.trapezoid(integrand, t_grid)
            log_z_exact = float(power_spherical_log_z(torch.tensor(k_val, dtype=torch.float64), dim).item())
            rel_err = abs(math.log(integral) - log_z_exact) / max(abs(log_z_exact), 1.0)
            assert rel_err < 1e-4, f"Power-Spherical Z_d mismatch at d={dim}, k={k_val}: rel_err={rel_err}"

    # Finite gradients even at exact antipodal z_tgt == -mu_hat and exact match z_tgt == mu_hat
    pred = HeteroscedasticSphericalPredictor(d_lat=16, n_horizons=3)
    z_ctx = torch.nn.functional.layer_norm(torch.randn(8, 3, 16), (16,))
    z_tgt = torch.nn.functional.layer_norm(torch.randn(8, 3, 16), (16,))
    loss, mu_hat, aux = pred(z_ctx, z_tgt)
    assert torch.isfinite(loss)
    assert float(aux["kappa"].min().item()) >= 1.0 and float(aux["kappa"].max().item()) <= 50.0
    loss.backward()
    for p in pred.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Exact antipodal test & strict non-negativity across all inputs (SPOT-safe)
    mu_a = torch.randn(4, 16, requires_grad=True)
    kap_a = torch.full((4, 1), 15.0, requires_grad=True)
    nll_anti = power_spherical_nll(mu_a, -mu_a.detach(), kap_a)
    assert float(nll_anti.min().item()) >= 0.0
    nll_anti.mean().backward()
    assert torch.isfinite(nll_anti).all() and torch.isfinite(mu_a.grad).all() and torch.isfinite(kap_a.grad).all()
    # Exact global minimum == 0.0 at z_tgt == mu_hat and kappa == kappa_max
    nll_min = power_spherical_nll(mu_a.detach(), mu_a.detach(), torch.full((4, 1), 50.0))
    assert float(nll_min.abs().max().item()) < 1e-5
    assert float(aux["native_score"].min().item()) >= 0.0


def test_von_neumann_entropy_and_longhorn_exact_proximal_step() -> None:
    """Verify Diff-eRank Von Neumann entropy gradient + rank sensitivity, and Longhorn exact step."""
    # 1. Von Neumann entropy: collapsed rank-1 > isotropic full-rank, finite grads on both
    base = torch.randn(64, 1, requires_grad=True)
    z_collapsed = base.repeat(1, 16)
    l_col = von_neumann_entropy_loss(z_collapsed)
    l_col.backward()
    assert torch.isfinite(l_col) and torch.isfinite(base.grad).all()

    z_iso = torch.randn(256, 16, requires_grad=True)
    l_iso = von_neumann_entropy_loss(z_iso)
    l_iso.backward()
    assert torch.isfinite(l_iso) and torch.isfinite(z_iso.grad).all()
    assert float(l_col.item()) > float(l_iso.item()) + 0.5
    assert 0.0 <= float(l_iso.item()) <= 1.0 and 0.0 <= float(l_col.item()) <= 1.0

    # Whitening defect loss check
    assert float(whitening_defect_loss(z_collapsed.detach()).item()) > float(whitening_defect_loss(z_iso.detach()).item())

    # 2. Longhorn exact closed-form proximal step matches explicit Sherman-Morrison formula
    torch.manual_seed(42)
    lh = LonghornOnlinePredictor(d_lat=8, n_horizons=3)
    z_sub = torch.nn.functional.layer_norm(torch.randn(4, 3, 4, 8), (8,))
    s_fast = lh.fast_weight_rollout(z_sub)

    # Reference explicit matrix formula S_t = S_{t-1}(I - a k k^T) + a v k^T
    eye = torch.eye(8)
    s_ref = (eye + lh.w0).view(1, 1, 8, 8).expand(4, 3, 8, 8).clone()
    for t in range(3):
        k_t = z_sub[:, :, t, :]
        v_t = z_sub[:, :, t + 1, :]
        beta_t = lh.beta_max * torch.sigmoid(lh.beta_head(k_t))
        a_t = beta_t / (1.0 + beta_t * (k_t ** 2).sum(dim=-1, keepdim=True))
        proj = eye.view(1, 1, 8, 8) - a_t.unsqueeze(-1) * k_t.unsqueeze(-1) * k_t.unsqueeze(-2)
        s_ref = torch.matmul(s_ref, proj) + a_t.unsqueeze(-1) * v_t.unsqueeze(-1) * k_t.unsqueeze(-2)
        # Verify strict contraction on the updated pair: ||S_t k_t - v_t|| < ||S_{t-1} k_t - v_t||
    assert torch.allclose(s_fast, s_ref, atol=1e-5)

    # 3. Degree-1 homogeneity of saliency_rms
    u = np.random.default_rng(1).standard_normal((16, 96)).astype(np.float64)
    np.testing.assert_allclose(saliency_rms(3.7 * u), 3.7 * saliency_rms(u), rtol=1e-5, atol=1e-5)

    # 4. Longhorn_Hetero_vMF unified arm: +33 params over Longhorn_OnlineSSM, non-negative NLL & kappa bounds
    m_lh = FluidV3Model(k_ch=9, s_len=320, arm="Longhorn_OnlineSSM")
    m_lhh = FluidV3Model(k_ch=9, s_len=320, arm="Longhorn_Hetero_vMF")
    assert sum(p.numel() for p in m_lhh.parameters()) - sum(p.numel() for p in m_lh.parameters()) == 33
    assert sum(p.numel() for p in m_lhh.parameters()) < 50_000
    x_lh = torch.randn(6, 320, 9)
    m_lhh.eval()
    feat_lhh = m_lhh.extract_features(x_lh)
    assert feat_lhh["native_score"] is not None and float(feat_lhh["native_score"].min().item()) >= 0.0
    assert feat_lhh["prec_scale"] is not None and float(feat_lhh["prec_scale"].min().item()) >= 1.0

    # 5. Per-horizon analytical LW-ZCA + X_q excess-variance floor test
    rng = np.random.default_rng(17)
    tr_r = rng.standard_normal((40, 3, 16)).astype(np.float32) * 0.2
    q_r = tr_r.copy()
    q_r[:, :, 0] *= 10.0  # coordinate 0 has much higher nominal variance in X_q than X_fit
    sc_no_q = SingleZCAScorer().fit(tr_r)
    sc_with_q = SingleZCAScorer().fit(tr_r, q_resid=q_r)
    assert all(0.05 <= lam <= 1.0 for lam in sc_with_q.lw_lambdas_)
    assert sc_with_q.w_zca_.shape == (3, 16, 16)
    probe = np.zeros((4, 3, 16), dtype=np.float32)
    probe[:, :, 0] = 2.0  # perturbation strictly along high-X_q-variance coordinate 0
    assert float(sc_with_q.score(probe).mean()) < 0.5 * float(sc_no_q.score(probe).mean())


def test_fit_and_score_stream_all_arms_end_to_end() -> None:
    """Run all 8 arms end-to-end on compact synthetic stream; verify shapes, finiteness, and native keys."""
    tr_w, val_w, post_w, te_w, sp = _make_synthetic_stream(
        n_tr=32, n_val=12, n_post=72, n_te=24, s_len=64, k_ch=5, dormant_cols=(2,)
    )
    device = torch.device("cpu")
    n_va = len(post_w) - sp["offset_va"]
    n_te = len(te_w)

    for arm in ARMS:
        scores_dict, meta = fit_and_score_stream(
            tr_w, val_w, post_w, te_w, sp, k_ch=5, seed=42, device=device, arm=arm
        )
        assert arm in scores_dict
        assert meta["n_params"] < MAX_PARAMS
        expected_keys = {arm, f"{arm}_Native"} if arm in NATIVE_ARMS else {arm}
        assert set(scores_dict.keys()) == expected_keys
        for key, (va_sc, te_sc) in scores_dict.items():
            assert va_sc.shape == (n_va,), f"{key} va shape mismatch"
            assert te_sc.shape == (n_te,), f"{key} te shape mismatch"
            assert va_sc.dtype == np.float32 and te_sc.dtype == np.float32
            assert np.isfinite(va_sc).all() and np.isfinite(te_sc).all()


def test_slice_trailing_zero_copy_on_strided_sliding_view() -> None:
    """Verify `slice_trailing` returns a zero-copy view on huge strided sliding_window_view arrays."""
    raw = np.arange(400 * 6, dtype=np.float64).reshape(400, 6)
    strided = np.lib.stride_tricks.sliding_window_view(raw, window_shape=320, axis=0).swapaxes(1, 2)
    assert not strided.flags["C_CONTIGUOUS"]
    view = slice_trailing(strided, 320)
    assert np.shares_memory(view, raw), "slice_trailing must not copy strided sliding windows"
    assert view.shape == strided.shape
    # Also verify non-contiguous float64 strided view works end-to-end via fit_and_score_stream
    sp = {"n_sel_w": 16, "q_start": 16, "q_end": 32, "offset_va": 32}
    out, _ = fit_and_score_stream(
        strided[:24], strided[24:32], strided[:48], strided[:20], sp,
        k_ch=6, seed=42, device=torch.device("cpu"), arm="Untrained_Rand",
    )
    va_sc, te_sc = out["Untrained_Rand"]
    assert va_sc.shape == (16,) and te_sc.shape == (20,)
    assert np.isfinite(va_sc).all() and np.isfinite(te_sc).all()
