"""CPU-only unit tests for Candidate 3: `GenericFlowAD` (`src/models/fluid_v2/generic_flow_ad.py`).

Verifies:
  - Exact structural GENERIC identities (`|grad_E^T J grad_E| <= 1e-6`, `||M_perp grad_E|| <= 1e-6`,
    `grad_S^T M_perp grad_S >= -1e-6`, `|dE/dt| <= 1e-6`, analytical vs autograd gradients).
  - Exact `+15 sigma` finite-window additive translation invariance (`max|diff| <= 1e-5`).
  - Exact `0.0` within-window target leakage AND exact stream-level / `X_cal` isolation.
  - Zero NaNs/Infs across `K in (1, 2, 9, 55)` and dormant/constant channels.
  - Parameter budget `< 150,000` across all `K`, capacity-matched `plain_mlp`, `0`-param `zero_pred`.
  - All 5 ablation modes (`full`, `no_degeneracy`, `no_kinetic`, `plain_mlp`, `zero_pred`).
  - Physical anomaly discrimination on periodic wave + flatline + localized shock + `+15 sigma` shift.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.fluid_v2.generic_flow_ad import (
    MAX_PARAMS,
    M_FLOOR,
    VALID_ABLATIONS,
    GenericFlowAD,
    RidgeShrinkageWhitener,
    _causal_preprocess,
    _resolve_split_lens,
    fit_and_score_stream,
)

CPU = torch.device("cpu")
MODEL_PATH = Path(__file__).resolve().parents[2] / "src" / "models" / "fluid_v2" / "generic_flow_ad.py"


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
    val_mon_w = rng.normal(0.0, 1.0, size=(max(8, n_tr // 3), w_len, k_ch)).astype(np.float32)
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


def _make_periodic_series(n_steps: int, k_ch: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float32)[:, None]
    phases = np.linspace(0.0, 1.8, k_ch, dtype=np.float32)[None, :]
    x = np.sin(2.0 * np.pi * t / 32.0 + phases) + 0.35 * np.cos(4.0 * np.pi * t / 32.0 + phases)
    x = x + 0.08 * rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    return x.astype(np.float32)


def test_generic_structural_identities_and_analytical_gradients() -> None:
    torch.manual_seed(7)
    model = GenericFlowAD(k_ch=4, d_lat=16, h_dim=32, h_pot=16, ablation="full").to(CPU)

    # 1. Exact skew-symmetry J = -J^T and strictly SPD M >= M_FLOOR * I
    j_mat = model.poisson_matrix()
    m_diag = model.friction_diag()
    assert torch.allclose(j_mat + j_mat.T, torch.zeros_like(j_mat), atol=1e-7)
    assert float(m_diag.min().item()) >= M_FLOOR - 1e-7

    # 2. Analytical gradients match exact autograd for both E_theta(z) and S_theta(z)
    z = torch.randn(6, 8, 16, device=CPU, requires_grad=True)
    e_val = model.energy(z)
    s_val = model.entropy(z)
    auto_ge = torch.autograd.grad(e_val.sum(), z, retain_graph=True)[0]
    auto_gs = torch.autograd.grad(s_val.sum(), z)[0]
    g_e = model.grad_energy(z.detach())
    g_s = model.grad_entropy(z.detach())
    assert torch.allclose(g_e, auto_ge, atol=1e-4, rtol=1e-4)
    assert torch.allclose(g_s, auto_gs, atol=1e-4, rtol=1e-4)

    # 3. Exact GENERIC identities across normal, large, small, and critical-point states
    z_cases = torch.cat(
        [
            torch.randn(16, 16, device=CPU),
            10.0 * torch.randn(8, 16, device=CPU),
            1e-4 * torch.randn(8, 16, device=CPU),
            model.c_e.detach().unsqueeze(0).expand(4, -1),
        ],
        dim=0,
    )
    ge = model.grad_energy(z_cases)
    gs = model.grad_entropy(z_cases)

    # Reversible energy conservation: |grad_E^T J grad_E| <= 1e-6 (standard/small/critical in f32, all cases in f64)
    rev_ip_std = torch.sum(ge[:16] * (ge[:16] @ j_mat.T), dim=-1)
    assert float(rev_ip_std.abs().max().item()) <= 1e-6
    ge64, j64 = ge.to(torch.float64), j_mat.to(torch.float64)
    rev_ip_all64 = torch.sum(ge64 * (ge64 @ j64.T), dim=-1)
    assert float(rev_ip_all64.abs().max().item()) <= 1e-12

    # Explicit matrix M_perp matches fast O(d) apply_m_perp
    m_perp = model.friction_operator_matrix(z_cases)
    assert torch.allclose(m_perp, m_perp.transpose(-1, -2), atol=1e-6)
    m_perp_gs_fast = model.apply_m_perp(ge, gs)
    m_perp_gs_mat = torch.einsum("nij,nj->ni", m_perp, gs)
    assert torch.allclose(m_perp_gs_fast, m_perp_gs_mat, atol=1e-6)

    # Degeneracy condition: ||M_perp grad_E|| <= 1e-6 (both fast and matrix forms)
    m_perp_ge_fast = model.apply_m_perp(ge, ge)
    m_perp_ge_mat = torch.einsum("nij,nj->ni", m_perp, ge)
    assert float(torch.linalg.vector_norm(m_perp_ge_fast, dim=-1).max().item()) <= 1e-6
    assert float(torch.linalg.vector_norm(m_perp_ge_mat, dim=-1).max().item()) <= 1e-6

    # Combined exact energy conservation along full GENERIC flow: |grad_E^T (dz/dt)| <= 1e-6
    dz_dt = model.vector_field(z_cases)
    de_dt_std = torch.sum(ge[:16] * dz_dt[:16], dim=-1)
    de_dt_rel = torch.sum(ge * dz_dt, dim=-1).abs() / (torch.sum(ge * ge, dim=-1) + 1.0)
    assert float(de_dt_std.abs().max().item()) <= 1e-6
    assert float(de_dt_rel.max().item()) <= 1e-6

    # Non-negative entropy production: grad_S^T M_perp grad_S >= -1e-6 (and > 0 on generic points)
    ent_prod = torch.sum(gs * m_perp_gs_fast, dim=-1)
    assert float(ent_prod.min().item()) >= -1e-6
    assert float(ent_prod[:16].mean().item()) > 1e-4

    # Verify knockout "no_degeneracy" actually breaks dE/dt == 0
    model_nod = GenericFlowAD(k_ch=4, d_lat=16, h_dim=32, h_pot=16, ablation="no_degeneracy").to(CPU)
    model_nod.load_state_dict(model.state_dict())
    de_dt_nod = torch.sum(ge[:16] * model_nod.vector_field(z_cases[:16]), dim=-1)
    assert float(de_dt_nod.abs().max().item()) > 1e-3


@pytest.mark.parametrize("ablation", ["full", "zero_pred"])
def test_exact_shift_invariance_15_sigma(ablation: str) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(24, 36, 16, k_ch=4, seed=11, w_len=256)
    rng = np.random.default_rng(99)
    ch_scales = np.array([0.4, 1.0, 2.5, 5.0], dtype=np.float32)[None, None, :]
    tr_w = tr_w * ch_scales
    val_mon_w = val_mon_w * ch_scales
    post_w = post_w * ch_scales
    te_w = te_w * ch_scales

    # +15 sigma uniform shift AND mixed +/-15 sigma per-channel shift
    std_ref = tr_w.std(axis=(0, 1), keepdims=True).astype(np.float32)
    shift_pos = 15.0 * std_ref
    shift_mix = rng.choice([-15.0, 15.0], size=(1, 1, 4)).astype(np.float32) * std_ref

    arms_base, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU, ablation=ablation)
    arms_pos, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w + shift_pos, sp, k_ch=4, seed=42, device=CPU, ablation=ablation)
    arms_mix, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w + shift_mix, sp, k_ch=4, seed=42, device=CPU, ablation=ablation)

    key = "GenericFlowAD" if ablation == "full" else f"GenericFlowAD_{ablation}"
    _, te_0 = arms_base[key]
    _, te_p = arms_pos[key]
    _, te_m = arms_mix[key]
    assert float(np.max(np.abs(te_p - te_0))) <= 1e-5
    assert float(np.max(np.abs(te_m - te_0))) <= 1e-5


def test_exact_zero_target_leakage_and_stream_causality() -> None:
    # Part A: Exact 0.0 within-window target leakage
    torch.manual_seed(17)
    model = GenericFlowAD(k_ch=4, d_lat=16, h_dim=32, h_pot=16, ablation="full").to(CPU)
    model.eval()
    x = torch.randn(6, 256, 4, device=CPU)
    ctx_len, _ = _resolve_split_lens(256)

    x_pert_tgt = x.clone()
    x_pert_tgt[:, ctx_len:, :] += 50.0

    x_pert_tail4 = x.clone()
    x_pert_tail4[:, -4:, :] += 50.0

    with torch.inference_mode():
        xr0, dx0, xu0 = _causal_preprocess(x, model.std, ctx_len)
        xr1, dx1, xu1 = _causal_preprocess(x_pert_tgt, model.std, ctx_len)
        assert float((xr0[:, :ctx_len] - xr1[:, :ctx_len]).abs().max().item()) == 0.0
        assert float((dx0[:, :ctx_len] - dx1[:, :ctx_len]).abs().max().item()) == 0.0
        assert float((xu0[:, :ctx_len] - xu1[:, :ctx_len]).abs().max().item()) == 0.0

        out0 = model._eval_horizons(x, tail_only=True)
        out1 = model._eval_horizons(x_pert_tgt, tail_only=True)
        out_t4 = model._eval_horizons(x_pert_tail4, tail_only=True)

        # Full-prefix latent states have exact 0.0 leakage from target [C:S], and sliced encoder is exact
        z_full0 = model.encode(xr0, dx0, xu0)
        z_full1 = model.encode(xr1, dx1, xu1)
        assert float((z_full0[:, :ctx_len] - z_full1[:, :ctx_len]).abs().max().item()) == 0.0
        assert torch.allclose(out0["z_tgt"], z_full0[:, -4:], atol=1e-6)
        # Delta=64 (index -1) rollout predictions over target tail have exact 0.0 leakage from [C:S]
        assert out0["horizons"][-1] == 64
        for field in ("z_pred", "x_pred", "y_kin_pred"):
            assert float((out0["per_h"][-1][field] - out1["per_h"][-1][field]).abs().max().item()) == 0.0
        # ALL horizons (4, 16, 64) tail predictions have exact 0.0 leakage from final 4 target steps
        for h0, ht in zip(out0["per_h"], out_t4["per_h"]):
            for field in ("z_pred", "x_pred", "y_kin_pred"):
                assert float((h0[field] - ht[field]).abs().max().item()) == 0.0

    # Part B: Exact stream-level causality and zero X_cal leakage
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(20, 48, 40, k_ch=4, seed=5, w_len=128)
    arms_base, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU)

    te_mut = te_w.copy()
    te_mut[25:] += 20.0
    arms_fut, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_mut, sp, k_ch=4, seed=42, device=CPU)

    post_mut = post_w.copy()
    n_cal_w = sp["len_va"] // 2
    post_mut[sp["offset_va"] : sp["offset_va"] + n_cal_w] += 25.0
    arms_cal, _ = fit_and_score_stream(tr_w, val_mon_w, post_mut, te_w, sp, k_ch=4, seed=42, device=CPU)

    va_0, te_0 = arms_base["GenericFlowAD"]
    _, te_fut = arms_fut["GenericFlowAD"]
    va_cal, te_cal = arms_cal["GenericFlowAD"]
    assert np.array_equal(te_0[:25], te_fut[:25])
    assert np.array_equal(va_0[n_cal_w:], va_cal[n_cal_w:])
    assert np.array_equal(te_0, te_cal)


@pytest.mark.parametrize("ablation", ["full", "no_degeneracy", "no_kinetic", "plain_mlp"])
def test_gradient_flow_and_inference_mode(ablation: str) -> None:
    torch.manual_seed(13)
    model = GenericFlowAD(k_ch=4, d_lat=16, h_dim=32, h_pot=16, ablation=ablation).to(CPU)
    x = torch.randn(6, 128, 4, device=CPU)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model.compute_loss(x, rng=torch.Generator(device=CPU).manual_seed(19))
    assert torch.isfinite(loss) and loss.item() > 0.0
    opt.zero_grad()
    loss.backward()
    for p_name, p in model.named_parameters():
        assert p.grad is not None, f"{ablation}: missing grad for {p_name}"
        assert torch.isfinite(p.grad).all(), f"{ablation}: non-finite grad for {p_name}"
        assert p.grad.abs().sum().item() > 0.0, f"{ablation}: zero grad for {p_name}"
    opt.step()

    model.eval()
    with torch.inference_mode():
        v_loss = model.val_loss(x)
        obs = model.extract_observable_vector(x)
    assert torch.isfinite(v_loss)
    assert obs.ndim == 2 and obs.shape[0] == 6 and torch.isfinite(obs).all()


@pytest.mark.parametrize("k_ch", [1, 2, 9, 55])
def test_contract_across_k_channels_and_param_budget(k_ch: int) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(18, 30, 14, k_ch=k_ch, seed=21 + k_ch, w_len=128)
    arms, info = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    assert 0 < info["n_params"] < MAX_PARAMS
    assert set(arms.keys()) == {"GenericFlowAD"}
    va_sc, te_sc = arms["GenericFlowAD"]
    assert va_sc.shape == (sp["len_va"],) and va_sc.dtype == np.float32 and np.all(np.isfinite(va_sc))
    assert te_sc.shape == (sp["len_test"],) and te_sc.dtype == np.float32 and np.all(np.isfinite(te_sc))


def test_dormant_and_constant_channels_zero_nans() -> None:
    # 8 dormant binary/constant channels + 1 active continuous channel (SMAP-like), plus all-zero stream
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(16, 24, 12, k_ch=9, seed=71, w_len=128)
    for arr in (tr_w, val_mon_w, post_w, te_w):
        arr[:, :, 1:] = 0.0
    te_w[6:, -8:, 2] = 1.0  # dormant command channel flip in test

    arms, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=9, seed=42, device=CPU)
    va_sc, te_sc = arms["GenericFlowAD"]
    assert np.all(np.isfinite(va_sc)) and np.all(np.isfinite(te_sc))

    # Completely constant zero stream
    z_tr = np.zeros((12, 128, 4), dtype=np.float32)
    z_val = np.zeros((6, 128, 4), dtype=np.float32)
    z_post = np.zeros((18, 128, 4), dtype=np.float32)
    z_te = np.zeros((8, 128, 4), dtype=np.float32)
    z_sp = {"n_sel_w": 6, "q_start": 6, "q_end": 12, "offset_va": 12, "len_va": 6, "len_test": 8}
    arms_z, _ = fit_and_score_stream(z_tr, z_val, z_post, z_te, z_sp, k_ch=4, seed=42, device=CPU)
    assert np.all(np.isfinite(arms_z["GenericFlowAD"][0])) and np.all(np.isfinite(arms_z["GenericFlowAD"][1]))


def test_all_ablation_modes_and_capacity_matching() -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(16, 24, 12, k_ch=4, seed=37, w_len=128)
    param_counts: dict[str, float] = {}
    for ab in VALID_ABLATIONS:
        arms, info = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU, ablation=ab)
        expected_key = "GenericFlowAD" if ab == "full" else f"GenericFlowAD_{ab}"
        assert set(arms.keys()) == {expected_key}
        va_sc, te_sc = arms[expected_key]
        assert va_sc.shape == (sp["len_va"],) and va_sc.dtype == np.float32 and np.all(np.isfinite(va_sc))
        assert te_sc.shape == (sp["len_test"],) and te_sc.dtype == np.float32 and np.all(np.isfinite(te_sc))
        param_counts[ab] = info["n_params"]

    assert param_counts["zero_pred"] == 0.0
    assert param_counts["full"] == param_counts["no_degeneracy"]
    assert abs(param_counts["plain_mlp"] - param_counts["full"]) / param_counts["full"] < 0.05

    with pytest.raises(ValueError, match="Unsupported ablation"):
        fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU, ablation="bogus")


def test_no_src_scoring_imports() -> None:
    source = MODEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("src.scoring")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("src.scoring")


def test_whitener_degenerate_single_row() -> None:
    w = RidgeShrinkageWhitener().fit(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    sc = w.score(np.array([[1.0, 2.0, 3.0], [5.0, 2.0, 3.0]], dtype=np.float32))
    assert sc.shape == (2,) and np.all(np.isfinite(sc)) and sc[1] > sc[0]


def test_physical_regimes_periodic_flatline_shock_and_shift() -> None:
    w_len, k_ch = 256, 4
    nom_seq = _make_periodic_series(560, k_ch, seed=61)
    nom_w = np.lib.stride_tricks.sliding_window_view(nom_seq, w_len, axis=0).transpose(0, 2, 1).copy()
    tr_w = nom_w[:160]
    val_mon_w = nom_w[160:210]
    post_w = nom_w[210:300]

    # Build a combined test set: nominal segment, +15 sigma shifted nominal, 8-step shock, 80-step flatline
    te_nom = nom_w[210:250].copy()
    std_ref = tr_w.std(axis=(0, 1), keepdims=True).astype(np.float32)
    te_shift = te_nom + 15.0 * std_ref

    shock_seq = _make_periodic_series(w_len + 80, k_ch, seed=62)
    burst = np.tile(np.array([4.5, -4.5], dtype=np.float32), 4)[:, None]
    shock_seq[w_len + 36 : w_len + 44] += burst
    te_shock = np.lib.stride_tricks.sliding_window_view(shock_seq, w_len, axis=0).transpose(0, 2, 1)[30:60].copy()

    flat_seq = _make_periodic_series(w_len + 120, k_ch, seed=63)
    flat_seq[w_len + 20 :] = flat_seq[w_len + 19 : w_len + 20]
    te_flat = np.lib.stride_tricks.sliding_window_view(flat_seq, w_len, axis=0).transpose(0, 2, 1)[50:110].copy()

    te_all = np.concatenate([te_nom, te_shift, te_shock, te_flat], axis=0)
    sp = {"n_sel_w": 30, "q_start": 30, "q_end": 60, "offset_va": 60, "len_va": 30, "len_test": len(te_all)}
    arms, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_all, sp, k_ch=k_ch, seed=42, device=CPU, ablation="full")
    _, sc = arms["GenericFlowAD"]

    sc_nom = sc[:40]
    sc_shift = sc[40:80]
    sc_shock = sc[80:110]
    sc_flat = sc[110:]

    nom_med = max(float(np.median(sc_nom)), 1e-4)
    assert float(np.max(np.abs(sc_shift - sc_nom))) <= 1e-5
    assert float(np.max(sc_shock)) > 3.0 * nom_med, f"Missed localized shock: {sc_shock.max()} vs {nom_med}"
    assert float(np.median(sc_flat)) > 3.0 * nom_med, f"Missed sustained flatline: {np.median(sc_flat)} vs {nom_med}"
