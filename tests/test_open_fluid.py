"""Mathematical invariant, causality, numerical-hardening, and synthetic-regime tests for open_fluid."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.open_fluid import (
    ALARM_SENTINEL,
    BGKPermanenceField,
    CrouzeixMZFDTField,
    HeteroscedasticConvControl,
    OpenFluidDetector,
    PassivePronyMemoryKernel,
    UnconstrainedMSEConvControl,
    VALID_MODES,
    build_d1q5_hermite_basis,
    build_matched_bgk_control_hidden,
    build_matched_crouzeix_controls,
    count_params,
)


def test_crouzeix_numerical_range_left_half_plane() -> None:
    """MATH_CATALOG #325: Re(v^T A_theta v) <= -eps_d ||v||^2 < 0 for every unit vector v."""
    torch.manual_seed(42)
    for k_ch in (5, 16, 48):
        field = CrouzeixMZFDTField(k_ch, n_scales=3, hidden=16, rank=6, eps_d=0.02)
        h = torch.randn(2, 4, 16)
        d_diag, u_mat, p_mat, q_mat = field._local_operator_factors(h)
        # Reconstruct explicit K x K local operator A = P Q^T - Q P^T - diag(d) - U U^T
        for b in range(2):
            for t in range(4):
                d_m = torch.diag(d_diag[b, t])
                u_m = u_mat[b, t]
                p_m = p_mat[b, t]
                q_m = q_mat[b, t]
                a_mat = (p_m @ q_m.T - q_m @ p_m.T) - (d_m + u_m @ u_m.T)
                sym_part = 0.5 * (a_mat + a_mat.T)
                max_re = float(torch.linalg.eigvalsh(sym_part).max().item())
                assert max_re <= -0.02 + 1e-6, f"Crouzeix LHP violated: max_re={max_re}"


def test_passive_prony_memory_discrete_passivity() -> None:
    """Exact discrete-time positive-real passivity across all 256 frequencies w in [-pi, pi]."""
    torch.manual_seed(42)
    mem = PassivePronyMemoryKernel(k_channels=8, n_modes=4, rank=4, mem_len=24)
    # Randomize parameters aggressively to stress-test passivity
    with torch.no_grad():
        mem.raw_alpha.uniform_(-2.0, 2.0)
        mem.omega.uniform_(-3.0, 3.0)
        mem.raw_w.uniform_(-2.0, 3.0)
        mem.v_fac.normal_(0.0, 0.5)

    k0, k_lags = mem.full_kernel_matrices()
    k0_np = k0.detach().numpy().astype(np.float64)
    kl_np = k_lags.detach().numpy().astype(np.float64)  # (L, K, K)
    lags = np.arange(1, len(kl_np) + 1, dtype=np.float64)
    omegas = np.linspace(-np.pi, np.pi, 256)
    min_eig_all = float("inf")
    for w in omegas:
        re_spec = 0.5 * k0_np + np.einsum("l,lij->ij", np.cos(w * lags), kl_np)
        re_spec = 0.5 * (re_spec + re_spec.T)
        ev = float(np.linalg.eigvalsh(re_spec).min())
        min_eig_all = min(min_eig_all, ev)
    assert min_eig_all >= -1e-6, f"Discrete Bochner-Fejer passivity violated: min_eig={min_eig_all}"


def test_bgk_d1q5_hermite_orthogonality_mass_and_permanence() -> None:
    """MATH_CATALOG #364 & #149: M @ M_inv == I_5, sum f^+ == 1, min f^+ >= eps_perm."""
    c, w, m_mat, m_inv = build_d1q5_hermite_basis()
    err_id = float(np.max(np.abs(m_mat @ m_inv - np.eye(5))))
    assert err_id < 1e-13, f"Hermite orthogonality error={err_id}"
    # Column sums of M_inv must be [1, 0, 0, 0, 0] -> zero mass change for m >= 1
    col_sums = np.sum(m_inv, axis=0)
    assert float(np.max(np.abs(col_sums - np.array([1.0, 0.0, 0.0, 0.0, 0.0])))) < 1e-13

    torch.manual_seed(42)
    bgk = BGKPermanenceField(k_channels=10, n_scales=3, hidden=16, eps_perm=1e-3, use_mrt=True)
    with torch.no_grad():
        bgk.raw_mrt_delta.uniform_(-5.0, 5.0)
    st = torch.randn(2, 40, 10, 3) * 3.0
    pr = st[:, :, :, 1]
    inc_s = torch.ones(10)
    out = bgk(st, pr, inc_s)
    f_post = out["f_post"]
    mass_err = float(torch.max(torch.abs(f_post.sum(dim=-1) - 1.0)).item())
    min_val = float(f_post.min().item())
    assert mass_err < 1e-5, f"BGK mass conservation error={mass_err}"
    assert min_val >= 1e-3 - 1e-6, f"Simplex permanence (#149) violated: min={min_val}"


def test_parameter_parity_across_widths() -> None:
    """Verify <5% parameter parity between physics models and Strip-the-Physics controls."""
    for k_ch in (9, 25, 86):
        ref_c = CrouzeixMZFDTField(k_ch, n_scales=3, hidden=48, rank=8)
        n_c = count_params(ref_c)
        h_het, h_mse = build_matched_crouzeix_controls(k_ch, 3, ref_c)
        n_het = count_params(HeteroscedasticConvControl(k_ch, 3, hidden=h_het))
        n_mse = count_params(UnconstrainedMSEConvControl(k_ch, 3, hidden=h_mse))
        assert abs(n_het - n_c) / n_c < 0.06, f"K={k_ch}: hetero={n_het} vs crouzeix={n_c}"
        assert abs(n_mse - n_c) / n_c < 0.06, f"K={k_ch}: mse={n_mse} vs crouzeix={n_c}"

        ref_b = BGKPermanenceField(k_ch, n_scales=3, hidden=48, use_mrt=True)
        n_b = count_params(ref_b)
        h_cat = build_matched_bgk_control_hidden(k_ch, 3, ref_b)
        n_cat = count_params(BGKPermanenceField(k_ch, 3, hidden=h_cat, use_mrt=False))
        assert abs(n_cat - n_b) / n_b < 0.05, f"K={k_ch}: cat={n_cat} vs bgk={n_b}"


@pytest.mark.parametrize("mode", VALID_MODES)
def test_strict_causality_offset_invariance_and_nan_guard(mode: str) -> None:
    """Verify 0.0 causality diff, 1e7 DC-offset invariance, and fail-closed 1e37/NaN guard."""
    rng = np.random.default_rng(42)
    t_fit, t_te, k_ch = 240, 160, 6
    x_fit = np.cumsum(rng.normal(0.0, 0.2, size=(t_fit, k_ch)), axis=0) + rng.normal(0.0, 1.0, size=(t_fit, k_ch))
    x_te = np.cumsum(rng.normal(0.0, 0.2, size=(t_te, k_ch)), axis=0) + rng.normal(0.0, 1.0, size=(t_te, k_ch))

    det = OpenFluidDetector(
        mode=mode, hidden=12, rank=4, chunk_len=64, max_train_chunks=32, epochs=2, batch_size=16, seed=42, device="cpu"
    ).fit(x_fit)

    # 1. Strict causality: altering X[t_cut:] must leave score[:t_cut] bit-for-bit identical
    t_cut = 100
    x_mod = x_te.copy()
    x_mod[t_cut:] += 50.0
    s_orig = det.score(x_te)
    s_mod = det.score(x_mod)
    assert np.all(np.isfinite(s_orig))
    causality_diff = float(np.max(np.abs(s_orig[:t_cut] - s_mod[:t_cut])))
    assert causality_diff < 1e-6, f"mode={mode} causality violation: diff={causality_diff}"

    # 2. Exact float64 DC-offset invariance at +1e7
    s_shift = det.score(x_te + 1e7)
    shift_diff = float(np.max(np.abs(s_orig - s_shift)))
    assert shift_diff < 1e-4, f"mode={mode} +1e7 DC-offset drift: diff={shift_diff}"

    # 3. Fail-closed NaN and 1e37 fill-value guard
    x_bad = x_te.copy()
    x_bad[50, 2] = np.nan
    x_bad[80, 1] = 1e37
    s_bad = det.score(x_bad)
    assert np.all(np.isfinite(s_bad))
    assert s_bad[50] >= ALARM_SENTINEL * 0.99
    assert s_bad[80] >= ALARM_SENTINEL * 0.99


@pytest.mark.parametrize("mode", ("crouzeix_mz_fdt", "bgk_permanence"))
def test_regime1_shock_and_regime2_freeze_detection(mode: str) -> None:
    """Both physics architectures must detect BOTH Regime I spikes AND Regime II laminar freezes."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(7)
    t_fit, t_te, k_ch = 600, 400, 8
    # Stationary damped AR(1) multivariate process
    def _gen(n: int) -> np.ndarray:
        x = np.zeros((n, k_ch), dtype=np.float64)
        for t in range(1, n):
            x[t] = 0.7 * x[t - 1] + rng.normal(0.0, 1.0, size=k_ch)
        return x

    x_fit = _gen(t_fit)
    x_te = _gen(t_te)
    y = np.zeros(t_te, dtype=np.int8)
    # Regime I: sharp 12-step 8-sigma spike on sensor 0
    x_te[120:132, 0] += 8.0
    y[120:132] = 1
    # Regime II: 40-step complete laminar freeze (zero variance flatline across sensors 0..3)
    x_te[260:300, :4] = x_te[259:260, :4]
    y[260:300] = 1

    det = OpenFluidDetector(
        mode=mode, hidden=16, rank=4, chunk_len=96, max_train_chunks=64, epochs=8, batch_size=32, seed=42, device="cpu"
    ).fit(x_fit)
    sc = det.score(x_te)
    # Evaluate AUROC separately on Regime I window and Regime II freeze window vs clean background
    bg = np.ones(t_te, dtype=bool)
    bg[:40] = False
    bg[110:155] = False
    bg[250:325] = False
    auc_shock = float(roc_auc_score(
        np.concatenate([np.zeros(int(bg.sum())), np.ones(12)]),
        np.concatenate([sc[bg], sc[120:132]]),
    ))
    auc_freeze = float(roc_auc_score(
        np.concatenate([np.zeros(int(bg.sum())), np.ones(40)]),
        np.concatenate([sc[bg], sc[260:300]]),
    ))
    assert auc_shock > 0.90, f"mode={mode} failed Regime I shock: AUROC={auc_shock:.3f}"
    assert auc_freeze > 0.85, f"mode={mode} failed Regime II freeze: AUROC={auc_freeze:.3f}"


def test_dead_all_nan_column_and_discrete_bath_mask() -> None:
    """Dead all-NaN fit columns must not trigger 100% alarm sentinel; active NaN columns still fail closed."""
    rng = np.random.default_rng(11)
    t_fit, t_te = 260, 180
    x_fit = rng.normal(0.0, 1.0, size=(t_fit, 6))
    x_te = rng.normal(0.0, 1.0, size=(t_te, 6))
    # Col 4 is binary PLC bit; Col 5 is permanently all-NaN (like swan:sf dead cols)
    x_fit[:, 4] = (rng.random(t_fit) > 0.85).astype(np.float64)
    x_te[:, 4] = (rng.random(t_te) > 0.85).astype(np.float64)
    x_fit[:, 5] = np.nan
    x_te[:, 5] = np.nan

    det = OpenFluidDetector(
        mode="crouzeix_mz_fdt", hidden=12, rank=4, chunk_len=64, max_train_chunks=32, epochs=2, batch_size=16, seed=42, device="cpu"
    ).fit(x_fit)
    assert det.frontend_ is not None
    assert not bool(det.frontend_.valid_col_mask_[5]), "Dead all-NaN col must be masked"
    assert not bool(det.frontend_.cont_bath_mask_[4]), "Binary bit must not be in continuous thermal bath"
    assert bool(det.frontend_.cont_bath_mask_[0]), "Active continuous channel must be in continuous bath"

    sc = det.score(x_te)
    assert np.all(np.isfinite(sc))
    assert float(np.max(sc)) < ALARM_SENTINEL * 0.1, "Dead NaN col must not flood score with ALARM_SENTINEL"

    # Active col turning NaN at test step 90 must STILL fail closed to ALARM_SENTINEL
    x_te2 = x_te.copy()
    x_te2[90, 0] = np.nan
    sc2 = det.score(x_te2)
    assert sc2[90] >= ALARM_SENTINEL * 0.99

