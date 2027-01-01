"""Mathematical, Causality, and Invariant Tests for Alien-Space Command Dev-19 Ablations.

Fast, deterministic tests (< 2s) verifying:
  1. Scoring-head ablation (Concept 1 Product-Space Fiber Bundle + Conformal Tail Pooling,
     Concept 2 Marginal Damped Tail-Surprisal Log-Sum-Exp).
  2. Directed FiLM Command Dynamics ablation (Concept 3) — added once film-ablation lands.
  3. Causal 3-Tap Orthogonal Laguerre Phase-Portrait Lift ablation (Concept 4) — added once
     laguerre-ablation lands.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Preserve canonical import order (src.models before scripts.*).
import src.models  # noqa: F401
from src.models.alien_command import directed_film_btsp as film_mod
from src.models.alien_command import laguerre_lift_btsp as lag_mod
from scripts.alien_cmd import ablate_scoring_dev19 as sc_mod


# ---------------------------------------------------------------------------
# Concept 1 & 2: Scoring-Head Ablation Tests
# ---------------------------------------------------------------------------


def test_scoring_partition_fiber_base_disjoint_and_exact() -> None:
    rng = np.random.default_rng(42)
    x_cont = rng.normal(0.0, 1.0, size=(128, 3))
    x_bin = rng.integers(0, 2, size=(128, 2)).astype(np.float64)
    x_const = np.full((128, 1), 0.999, dtype=np.float64)
    x_tr = np.concatenate([x_cont, x_bin, x_const], axis=1)

    f_idx, b_idx = sc_mod.partition_fiber_base(x_tr)
    assert f_idx.tolist() == [0, 1, 2]
    assert b_idx.tolist() == [3, 4, 5]
    assert set(f_idx).isdisjoint(set(b_idx))
    assert sorted(set(f_idx) | set(b_idx)) == list(range(6))

    # Pure continuous and pure binary edge cases
    f_all, b_none = sc_mod.partition_fiber_base(x_cont)
    assert f_all.tolist() == [0, 1, 2] and len(b_none) == 0
    f_none, b_all = sc_mod.partition_fiber_base(np.concatenate([x_bin, x_const], axis=1))
    assert len(f_none) == 0 and b_all.tolist() == [0, 1, 2]


def test_scoring_conformal_pvals_range_exactness_and_monotonicity() -> None:
    rng = np.random.default_rng(7)
    s_sel = rng.exponential(1.0, size=64)
    s_q = rng.exponential(1.0, size=64)
    ref = sc_mod.fit_conformal_ref(s_sel, s_q, min_warm=16)
    n_ref = len(ref)
    assert n_ref == (64 - 16) * 2
    assert np.all(np.diff(ref) >= 0.0)

    grid = np.array([-10.0, 0.0, 0.5, 1.5, 5.0, 1e6], dtype=np.float64)
    pvals = sc_mod.empirical_upper_pvals(ref, grid)

    assert np.all(pvals > 0.0) and np.all(pvals <= 1.0)
    assert np.isclose(pvals[-1], 1.0 / (n_ref + 1.0))
    assert np.isclose(pvals[0], 1.0)
    assert np.all(np.diff(pvals) <= 0.0)

    # Brute-force verification of exact empirical tail probability formula
    expected = np.array([(1.0 + np.sum(ref >= v)) / (n_ref + 1.0) for v in grid])
    np.testing.assert_allclose(pvals, expected, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(
    "n_cont,n_bin",
    [(4, 4), (6, 0), (0, 6)],
    ids=["mixed", "all_cont", "all_bin"],
)
def test_scoring_strict_causality_plus100_perturbation(n_cont: int, n_bin: int) -> None:
    rng = np.random.default_rng(42 + n_cont * 10 + n_bin)
    t_tr, t_ref, t_te, t0 = 128, 80, 96, 47
    k_tot = n_cont + n_bin

    def _make_x(n: int) -> np.ndarray:
        cols = []
        if n_cont:
            cols.append(rng.normal(0.0, 1.0, size=(n, n_cont)))
        if n_bin:
            cols.append(rng.integers(0, 2, size=(n, n_bin)).astype(np.float64))
        return np.concatenate(cols, axis=1)

    x_tr, x_sel, x_q, x_te = _make_x(t_tr), _make_x(t_ref), _make_x(t_ref), _make_x(t_te)
    r_sel = rng.normal(0.0, 0.3, size=(t_ref, k_tot))
    r_q = rng.normal(0.0, 0.3, size=(t_ref, k_tot))
    r_te = rng.normal(0.0, 0.3, size=(t_te, k_tot))

    state, _ = sc_mod.fit_all_scoring_heads(x_tr, x_sel, x_q, r_sel, r_q)
    orig, _ = sc_mod.score_all_heads(x_te, r_te, state)

    x_pert, r_pert = x_te.copy(), r_te.copy()
    x_pert[t0 + 1 :] += 100.0
    r_pert[t0 + 1 :] += 100.0
    pert, _ = sc_mod.score_all_heads(x_pert, r_pert, state)

    for head in sc_mod.HEAD_NAMES:
        max_diff = float(np.max(np.abs(orig[head][: t0 + 1] - pert[head][: t0 + 1])))
        assert max_diff == 0.0, f"Causality violation on {head}: max_diff={max_diff}"
        assert np.all(np.isfinite(pert[head]))


def test_scoring_marginal_lse_sandwich_monotonicity_and_overflow() -> None:
    rng = np.random.default_rng(123)
    r_sel = rng.normal(0.0, 0.5, size=(96, 8))
    r_q = rng.normal(0.0, 0.5, size=(96, 8))
    r_te = rng.normal(0.0, 1.5, size=(64, 8))
    st = sc_mod.fit_coord_damped_stats(r_sel, r_q)

    u = (r_te - st["mu"][None, :]) * st["gain"][None, :]
    z = np.log1p(u * u)
    z_mean = np.mean(z, axis=1)
    z_max = np.max(z, axis=1)

    lse_vals = [sc_mod.score_marginal_lse(r_te, st, beta=b, gauss=False) for b in (1.0, 2.0, 4.0, 8.0)]
    for s in lse_vals:
        assert np.all(s >= z_mean - 1e-5)
        assert np.all(s <= z_max + 1e-5)
    for lo, hi in zip(lse_vals[:-1], lse_vals[1:]):
        assert np.all(hi >= lo - 1e-5)

    # Overflow safety under huge +1e5 shock
    r_huge = r_te.copy()
    r_huge[10, 0] = 1e5
    for gauss in (False, True):
        s_huge = sc_mod.score_marginal_lse(r_huge, st, beta=8.0, gauss=gauss)
        assert np.all(np.isfinite(s_huge))


def test_scoring_single_space_reduction_and_no_cal_leakage_signature() -> None:
    sig = inspect.signature(sc_mod.fit_all_scoring_heads)
    assert list(sig.parameters.keys()) == ["x_tr_seq", "x_sel_seq", "x_q_seq", "res_sel", "res_q"]

    rng = np.random.default_rng(99)
    x_tr = rng.normal(0.0, 1.0, size=(100, 5))
    x_sel = rng.normal(0.0, 1.0, size=(64, 5))
    x_q = rng.normal(0.0, 1.0, size=(64, 5))
    x_te = rng.normal(0.0, 1.0, size=(48, 5))
    r_sel = rng.normal(0.0, 0.4, size=(64, 5))
    r_q = rng.normal(0.0, 0.4, size=(64, 5))
    r_te = rng.normal(0.0, 0.4, size=(48, 5))

    state, _ = sc_mod.fit_all_scoring_heads(x_tr, x_sel, x_q, r_sel, r_q)
    assert not state["c1"]["has_split"]
    scores, _ = sc_mod.score_all_heads(x_te, r_te, state)

    np.testing.assert_array_equal(scores["Fiber-Res-Tippett"], scores["Resolvent"])
    np.testing.assert_array_equal(scores["Fiber-Res-Fisher"], scores["Resolvent"])
    np.testing.assert_array_equal(scores["Fiber-Cauchy-Tippett"], scores["CauchyNLL"])
    np.testing.assert_array_equal(scores["Fiber-Cauchy-Fisher"], scores["CauchyNLL"])
    np.testing.assert_array_equal(scores["Fiber-Bern-Tippett"], scores["CauchyNLL"])
    np.testing.assert_array_equal(scores["Fiber-Bern-Fisher"], scores["CauchyNLL"])


def test_scoring_fiber_cauchy_and_bern_fisher_exact_formula() -> None:
    rng = np.random.default_rng(77)
    x_tr = np.concatenate([rng.normal(0.0, 1.0, (128, 3)), rng.integers(0, 2, (128, 3)).astype(np.float64)], axis=1)
    x_sel = np.concatenate([rng.normal(0.0, 1.0, (80, 3)), rng.integers(0, 2, (80, 3)).astype(np.float64)], axis=1)
    x_q = np.concatenate([rng.normal(0.0, 1.0, (80, 3)), rng.integers(0, 2, (80, 3)).astype(np.float64)], axis=1)
    x_te = np.concatenate([rng.normal(0.0, 1.0, (64, 3)), rng.integers(0, 2, (64, 3)).astype(np.float64)], axis=1)
    r_sel = rng.normal(0.0, 0.4, (80, 6))
    r_q = rng.normal(0.0, 0.4, (80, 6))
    r_te = rng.normal(0.0, 0.4, (64, 6))

    state, _ = sc_mod.fit_all_scoring_heads(x_tr, x_sel, x_q, r_sel, r_q)
    scores, _ = sc_mod.score_all_heads(x_te, r_te, state)
    c1 = state["c1"]
    pf_c = sc_mod.empirical_upper_pvals(c1["ref_c_f"], sc_mod.score_cauchy_nll(r_te[:, c1["f_idx"]], c1["st_f"]))
    pb_c = sc_mod.empirical_upper_pvals(c1["ref_c_b"], sc_mod.score_cauchy_nll(r_te[:, c1["b_idx"]], c1["st_b"]))
    pb_m = sc_mod.empirical_upper_pvals(c1["ref_m_b"], sc_mod.score_markov_base(x_te[:, c1["b_idx"]], c1["mkv_b"]))

    exp_cf = (-2.0 * (np.log(pf_c) + np.log(pb_c))).astype(np.float32)
    exp_bf = (-2.0 * (np.log(pf_c) + np.log(pb_m))).astype(np.float32)
    np.testing.assert_allclose(scores["Fiber-Cauchy-Fisher"], exp_cf, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(scores["Fiber-Bern-Fisher"], exp_bf, rtol=0.0, atol=1e-6)
    assert np.all(scores["Fiber-Cauchy-Fisher"] >= 0.0) and np.all(scores["Fiber-Bern-Fisher"] >= 0.0)


# ---------------------------------------------------------------------------
# Concept 3: Directed Command-Modulated FiLM BTSP Tests
# ---------------------------------------------------------------------------


def _make_mixed_windows(seed: int = 42, n_steps: int = 160, n_cont: int = 3, n_bin: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [rng.normal(0.0, 1.0, size=(n_steps, n_cont)), rng.integers(0, 2, size=(n_steps, n_bin)).astype(np.float64)],
        axis=1,
    ).astype(np.float32)
    wins = np.stack([x[i : i + 16] for i in range(n_steps - 16)], axis=0)
    return x, wins


def test_film_identity_when_no_binary_or_at_zero_init() -> None:
    torch.manual_seed(42)
    x_cont = torch.randn(1, 32, 6)
    m_nobin = film_mod.FiLMCmdCABTSP(input_dim=6, d_node=8, d_ca3=12, bin_mask=np.zeros(6, dtype=bool))
    assert not m_nobin.is_film_active
    assert m_nobin.param_overhead() == 0
    ye0, yb0, ph0 = m_nobin.backbone.encode_ca3(x_cont)
    ye1, yb1, ph1 = m_nobin.encode_ca3(x_cont)
    assert float(torch.max(torch.abs(ph1 - ph0)).item()) == 0.0
    assert float(torch.max(torch.abs(yb1 - yb0)).item()) == 0.0
    assert float(torch.max(torch.abs(ye1 - ye0)).item()) == 0.0

    # All-binary stream also stays cleanly inactive with zero parameter overhead
    m_allbin = film_mod.DirectedFiLMCABTSP(input_dim=6, d_node=8, d_ca3=12, bin_mask=np.ones(6, dtype=bool))
    assert not m_allbin.is_film_active
    assert m_allbin.param_overhead() == 0

    # Mixed stream at W_film=0, b_film=0 init must reproduce Phi_tilde == Phi identically
    bm = np.array([False, False, False, True, True, True], dtype=bool)
    m_mix = film_mod.FiLMCmdCABTSP(input_dim=6, d_node=8, d_ca3=12, bin_mask=bm)
    assert m_mix.is_film_active
    assert m_mix.param_overhead() == 3 * 12 + 12
    _, yb_raw, ph_raw = m_mix.backbone.encode_ca3(x_cont)
    _, yb_film, ph_film = m_mix.encode_ca3(x_cont)
    assert float(torch.max(torch.abs(ph_film - ph_raw)).item()) == 0.0
    assert float(torch.max(torch.abs(yb_film - yb_raw)).item()) == 0.0


def test_film_causal_ema_jit_numba_parity_and_causality() -> None:
    rng = np.random.default_rng(11)
    u = rng.integers(0, 2, size=(64, 4)).astype(np.float64)
    ema_nb = film_mod.causal_command_ema(u, alpha_u=0.25)
    ema_jt = film_mod._causal_ema_jit(torch.from_numpy(u).unsqueeze(0), 0.25)[0].numpy()
    np.testing.assert_allclose(ema_nb, ema_jt, rtol=0.0, atol=1e-12)

    u_pert = u.copy()
    u_pert[31:] += 100.0
    ema_pert = film_mod.causal_command_ema(u_pert, alpha_u=0.25)
    assert float(np.max(np.abs(ema_nb[:31] - ema_pert[:31]))) == 0.0


@pytest.mark.parametrize(
    "cls,directed",
    [(film_mod.FiLMCmdCABTSP, False), (film_mod.DirectedFiLMCABTSP, True)],
    ids=["arm3a_film", "arm3b_directed_film"],
)
def test_film_causality_zero_self_leakage_directed_mask_and_weight_bounds(
    cls: type, directed: bool
) -> None:
    _, wins = _make_mixed_windows(seed=42, n_steps=160, n_cont=3, n_bin=3)
    tr_w, sel_w, q_w, te_w = wins[:64], wins[64:96], wins[96:120], wins[120:]
    k_ch = 6

    mdl = cls(input_dim=k_ch, d_node=8, d_ca3=12)
    mdl.fit_two_phase(tr_w, sel_w, q_w, torch.device("cpu"), p1_epochs=4, p2_epochs=4, seed=42)

    # Zero self-leakage mask M_kk == 0
    assert float(torch.max(torch.abs(torch.diag(mdl.backbone.off_diag))).item()) == 0.0

    # Exact autograd Jacobian verification: M_kk == 0, no future leakage, Arm 3b F->B == 0
    x_jac = torch.randn(1, 10, k_ch, requires_grad=True)
    _, yb_j, _ = mdl.encode_ca3(x_jac)
    bm = mdl.bin_mask.cpu().numpy()
    for k in range(k_ch):
        grad = torch.autograd.grad(yb_j[0, 5, k], x_jac, retain_graph=True)[0][0]
        assert float(grad[5, k].abs().item()) == 0.0, f"Self-leakage on channel {k}"
        assert float(grad[6:].abs().max().item()) == 0.0, f"Future leakage on channel {k}"
        if directed and bm[k]:
            assert float(grad[:, ~bm].abs().max().item()) == 0.0, f"F->B leakage on binary channel {k}"

    # Strict +100 future perturbation causality and |W| <= 2.5 bound
    t0 = 10
    te_pert = te_w.copy()
    te_pert[t0 + 1 :, :, :] += 100.0
    sc_base, _ = mdl.score_block_both(te_w, enable_plasticity=True)
    sc_pert, info_p = mdl.score_block_both(te_pert, enable_plasticity=True)
    for head in ("Resolvent", "CauchyNLL"):
        assert float(np.max(np.abs(sc_base[head][: t0 + 1] - sc_pert[head][: t0 + 1]))) == 0.0
        assert np.all(np.isfinite(sc_pert[head]))
    assert info_p["max_abs_w"] <= 2.5 + 1e-9


def test_film_classical_control_causality_and_mask() -> None:
    _, wins = _make_mixed_windows(seed=123, n_steps=160, n_cont=3, n_bin=3)
    tr_w, sel_w, q_w, te_w = wins[:64], wins[64:96], wins[96:120], wins[120:]
    nlms = film_mod.DirectedCmdEMA_NLMS(input_dim=6)
    nlms.fit(tr_w, sel_w, q_w)

    # Zero self-leakage and F->B isolation on NLMS feature mask
    assert nlms._feat_mask is not None
    for k in range(6):
        assert nlms._feat_mask[k, k] == 0.0
        if nlms.bin_mask_[k]:
            assert np.all(nlms._feat_mask[k, :6][~nlms.bin_mask_] == 0.0)
            assert np.all(nlms._feat_mask[k, 6:] == 0.0)

    t0 = 10
    te_pert = te_w.copy()
    te_pert[t0 + 1 :, :, :] += 100.0
    sc_b, _ = nlms.score_block_both(te_w)
    sc_p, _ = nlms.score_block_both(te_pert)
    for head in ("Resolvent", "CauchyNLL"):
        assert float(np.max(np.abs(sc_b[head][: t0 + 1] - sc_p[head][: t0 + 1]))) == 0.0


# ---------------------------------------------------------------------------
# Concept 4: Causal 3-Tap Orthogonal Laguerre Phase-Portrait Lift Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pole", [0.5, 0.7, 0.85], ids=["a05", "a07", "a085"])
def test_laguerre_discrete_orthonormality_and_np_torch_parity(pole: float) -> None:
    err_np, gram = lag_mod.verify_laguerre_orthonormality(pole=pole, horizon=512)
    assert err_np < 1e-5, f"Orthonormality error {err_np} >= 1e-5 for pole={pole}"
    np.testing.assert_allclose(gram, np.eye(3), rtol=0.0, atol=1e-5)

    imp_t = torch.zeros(512, dtype=torch.float64)
    imp_t[0] = 1.0
    h_t = lag_mod.laguerre_lift_causal(imp_t, pole=pole)
    err_pt = float(torch.max(torch.abs(h_t.T @ h_t - torch.eye(3, dtype=torch.float64))).item())
    assert err_pt < 1e-5

    rng = np.random.default_rng(42)
    seq = rng.normal(0.0, 1.0, size=(2, 64, 4))
    l_np = lag_mod.laguerre_lift_causal(seq, pole=pole)
    l_pt = lag_mod.laguerre_lift_causal(torch.from_numpy(seq), pole=pole).numpy()
    np.testing.assert_allclose(l_np, l_pt, rtol=0.0, atol=1e-12)


def test_laguerre_filter_strict_causality_plus100() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(2, 64, 5))
    x_pert = x.copy()
    t0 = 30
    x_pert[:, t0 + 1 :, :] += 100.0

    l_base = lag_mod.laguerre_lift_causal(x, pole=0.7)
    l_pert = lag_mod.laguerre_lift_causal(x_pert, pole=0.7)
    assert float(np.max(np.abs(l_base[:, : t0 + 1] - l_pert[:, : t0 + 1]))) == 0.0

    lt_base = lag_mod.laguerre_lift_causal(torch.from_numpy(x), pole=0.7)
    lt_pert = lag_mod.laguerre_lift_causal(torch.from_numpy(x_pert), pole=0.7)
    assert float(torch.max(torch.abs(lt_base[:, : t0 + 1] - lt_pert[:, : t0 + 1])).item()) == 0.0


@pytest.mark.parametrize(
    "cls,expect_past_self",
    [(lag_mod.LaguerrePeerCABTSP, False), (lag_mod.LaguerreSelfLagCABTSP, True)],
    ids=["arm4a_peer", "arm4b_selflag"],
)
def test_laguerre_models_zero_self_leakage_causality_and_weight_bounds(
    cls: type, expect_past_self: bool
) -> None:
    torch.manual_seed(42)
    k_ch = 6
    mdl = cls(input_dim=k_ch, d_node=8, d_ca3=12, pole=0.7)
    assert float(torch.max(torch.abs(torch.diag(mdl.backbone.off_diag))).item()) == 0.0

    # Autograd Jacobian verification of M_kk == 0 and strict 1-step self lag
    xt = torch.randn(1, 16, k_ch, requires_grad=True)
    _, yb, phi = mdl.encode_ca3(xt)
    grad_phi = torch.autograd.grad(phi[0, 10, 2].sum(), xt, retain_graph=True)[0][0]
    grad_yb = torch.autograd.grad(yb[0, 10, 2], xt)[0][0]
    for g in (grad_phi, grad_yb):
        assert float(g[11:, :].abs().max().item()) == 0.0, "Future leakage detected"
        assert float(g[10, 2].abs().item()) == 0.0, "Present self-leakage detected"
        if not expect_past_self:
            assert float(g[:10, 2].abs().max().item()) == 0.0, "Arm 4a leaked past self"
        else:
            assert float(g[:10, 2].abs().max().item()) > 0.0, "Arm 4b missing 1-step past self signal"

    # End-to-end strict +100 future causality, zero-seam chunking, and |W| <= 2.5 bound
    rng = np.random.default_rng(42)
    s = rng.normal(0.0, 1.0, size=(160, k_ch)).astype(np.float32)
    wins = np.stack([s[i : i + 16] for i in range(144)], axis=0)
    tr_w, sel_w, q_w, te_w = wins[:60], wins[60:92], wins[92:120], wins[120:]
    mdl.fit_two_phase(tr_w, sel_w, q_w, torch.device("cpu"), p1_epochs=3, p2_epochs=3, seed=42)

    # Chunked vs full-sequence encoding parity (zero seam error)
    ye_full, yb_full, ph_full = mdl.backbone._encode_ca3_batched(s[:40], batch_size=64)
    ye_chk, yb_chk, ph_chk = mdl.backbone._encode_ca3_batched(s[:40], batch_size=13)
    np.testing.assert_allclose(ye_full, ye_chk, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(yb_full, yb_chk, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(ph_full, ph_chk, rtol=0.0, atol=1e-5)

    t0 = 10
    te_pert = te_w.copy()
    te_pert[t0 + 1 :, :, :] += 100.0
    sc_b, _ = mdl.score_block_both_heads(te_w, enable_plasticity=True)
    sc_p, info_p = mdl.score_block_both_heads(te_pert, enable_plasticity=True)
    for head in ("resolvent", "cauchy_nll"):
        assert float(np.max(np.abs(sc_b[head][: t0 + 1] - sc_p[head][: t0 + 1]))) == 0.0
        assert np.all(np.isfinite(sc_p[head]))
    assert info_p["max_abs_w"] <= 2.5 + 1e-9


def test_laguerre_classical_control_causality_and_zero_self_diag() -> None:
    rng = np.random.default_rng(123)
    s = rng.normal(0.0, 1.0, size=(160, 5)).astype(np.float32)
    wins = np.stack([s[i : i + 16] for i in range(144)], axis=0)
    tr_w, sel_w, q_w, te_w = wins[:60], wins[60:92], wins[92:120], wins[120:]

    nlms = lag_mod.LaguerreSelfLagNLMS(input_dim=5, pole=0.7)
    nlms.fit(tr_w, sel_w, q_w)
    assert nlms.w_peer0_ is not None
    assert float(np.max(np.abs(np.diag(nlms.w_peer0_)))) == 0.0

    t0 = 10
    te_pert = te_w.copy()
    te_pert[t0 + 1 :, :, :] += 100.0
    sc_b, _ = nlms.score_block_both_heads(te_w)
    sc_p, _ = nlms.score_block_both_heads(te_pert)
    for head in ("resolvent", "cauchy_nll"):
        assert float(np.max(np.abs(sc_b[head][: t0 + 1] - sc_p[head][: t0 + 1]))) == 0.0


def test_aggregator_analytical_chance_bounds_and_monotonicity() -> None:
    from scripts.alien_cmd import aggregate_dev19_ablation as agg_mod

    # For L=1 point anomaly: E[pAUC_alpha] = 1 - (1 - (1-a)^2)/(2a) = a / 2 exactly
    c1 = agg_mod.analytical_random_pauc([(10, 11)])
    assert np.isclose(c1["chance_pauc5"], 0.025, rtol=0.0, atol=1e-12)
    assert np.isclose(c1["chance_pauc1"], 0.005, rtol=0.0, atol=1e-12)
    assert np.isclose(c1["chance_early64"], 0.025, rtol=0.0, atol=1e-12)

    # Strictly monotone in event length L and bounded in (0, 1)
    c_short = agg_mod.analytical_random_pauc([(0, 10)])
    c_med = agg_mod.analytical_random_pauc([(0, 100)])
    c_long = agg_mod.analytical_random_pauc([(0, 1000)])
    assert 0.0 < c_short["chance_pauc5"] < c_med["chance_pauc5"] < c_long["chance_pauc5"] < 1.0
    assert 0.0 < c_short["chance_pauc1"] < c_med["chance_pauc1"] < c_long["chance_pauc1"] < 1.0
    # early64 caps L at 64, so L=100 and L=1000 share identical chance_early64
    assert np.isclose(c_med["chance_early64"], c_long["chance_early64"], rtol=0.0, atol=1e-15)
