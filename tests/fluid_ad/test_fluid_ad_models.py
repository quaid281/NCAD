"""CPU-only mathematical invariant, causality, and dual-regime tests for `src/models/fluid_ad/`."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.fluid_ad import (
    FLUID_AD_BUILDERS,
    FLUID_AD_EXTRACTORS,
    BrenierFlowAD,
    HelmholtzFluidNet,
    SpectralNSOperatorAD,
    TailMatchedUnion,
    extract_classical_fluid64,
    extract_classical_spectral_h1,
    score_split_blocks,
)

CPU = torch.device("cpu")


def _make_split(n_tr: int, n_post: int, n_te: int, k_ch: int, seed: int = 42, w_len: int = 128):
    rng = np.random.default_rng(seed)
    tr_w = rng.normal(0.0, 1.0, size=(n_tr, w_len, k_ch)).astype(np.float32)
    val_mon_w = rng.normal(0.0, 1.0, size=(max(16, n_tr // 3), w_len, k_ch)).astype(np.float32)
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


def test_helmholtz_structural_invariants_and_exact_grad_phi() -> None:
    torch.manual_seed(7)
    model = HelmholtzFluidNet(k_ch=4, d_lat=12, h_dim=24, h_phi=16, rank=3).to(CPU)
    q_mat = model.q_matrix()
    d_mat = model.damping_matrix()
    j_mat = model.circulation_matrix()

    assert torch.allclose(q_mat, q_mat.T, atol=1e-6)
    assert float(torch.linalg.eigvalsh(q_mat).min().item()) >= 0.1 - 1e-6
    assert torch.allclose(d_mat, d_mat.T, atol=1e-6)
    assert float(torch.linalg.eigvalsh(d_mat).min().item()) >= 0.05 - 1e-6
    assert torch.allclose(j_mat + j_mat.T, torch.zeros_like(j_mat), atol=1e-6)

    z = torch.randn(5, 16, 12, device=CPU, requires_grad=True)
    phi_val = model.phi(z)
    assert torch.all(phi_val >= -1e-6)
    auto_grad = torch.autograd.grad(phi_val.sum(), z)[0]
    anal_grad = model.grad_phi(z.detach())
    assert torch.allclose(anal_grad, auto_grad, atol=1e-4, rtol=1e-4)

    # Exact Helmholtz-Hodge orthogonality: (-D g).g <= 0 and (J g).g == 0
    g = anal_grad.reshape(-1, 12)
    diss_ip = torch.sum((-g @ d_mat.T) * g, dim=-1)
    circ_ip = torch.sum((g @ j_mat.T) * g, dim=-1)
    assert torch.all(diss_ip <= 1e-6)
    assert torch.allclose(circ_ip, torch.zeros_like(circ_ip), atol=1e-5)


def test_spectral_ns_cayley_unitarity_and_galilean_invariance() -> None:
    torch.manual_seed(11)
    model = SpectralNSOperatorAD(k_ch=5, s_len=64, d_model=16).to(CPU)
    for blk in model.blocks:
        u_mat = blk.cayley_orthogonal()
        eye = torch.eye(u_mat.shape[0], device=CPU)
        assert torch.allclose(u_mat.T @ u_mat, eye, atol=1e-5)
        assert torch.allclose(u_mat @ u_mat.T, eye, atol=1e-5)
        assert torch.all(blk.viscosity > 0.0)

    model.eval()
    x = torch.randn(4, 64, 5, device=CPU)
    shift = torch.full((4, 1, 5), 5.0, device=CPU)
    with torch.inference_mode():
        obs0 = model.extract_observables(x)
        obs1 = model.extract_observables(x + shift)
    assert torch.allclose(obs0["shock"], obs1["shock"], atol=1e-4, rtol=1e-4)
    assert torch.all(obs1["state"] > obs0["state"] + 1.0)


@pytest.mark.parametrize(
    "name,ctor",
    [
        ("HelmholtzFluid", lambda: HelmholtzFluidNet(k_ch=4, d_lat=12, h_dim=24, h_phi=16)),
        ("SpectralNS", lambda: SpectralNSOperatorAD(k_ch=4, s_len=64, d_model=16)),
        ("BrenierFlow", lambda: BrenierFlowAD(k_ch=4, s_len=64, d_model=24)),
    ],
)
def test_gradient_flow_and_inference_observables(name: str, ctor) -> None:
    torch.manual_seed(13)
    model = ctor().to(CPU)
    x = torch.randn(8, 64, 4, device=CPU)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model.compute_loss(x, rng=torch.Generator(device=CPU).manual_seed(19))
    assert torch.isfinite(loss) and loss.item() > 0.0
    opt.zero_grad()
    loss.backward()
    for p_name, p in model.named_parameters():
        assert p.grad is not None, f"{name}: missing grad for {p_name}"
        assert torch.isfinite(p.grad).all(), f"{name}: non-finite grad for {p_name}"
        assert p.grad.abs().sum().item() > 0.0, f"{name}: zero grad for {p_name}"
    opt.step()

    model.eval()
    with torch.inference_mode():
        v_loss = model.val_loss(x)
        obs = model.extract_observables(x)
    assert torch.isfinite(v_loss)
    for key in ("shock", "state"):
        assert obs[key].shape == (8,) and torch.isfinite(obs[key]).all()


@pytest.mark.parametrize("model_name", ["HelmholtzFluid", "SpectralNS", "BrenierFlow"])
@pytest.mark.parametrize("k_ch", [1, 25])
def test_contract_k1_and_k25_and_param_budget(model_name: str, k_ch: int) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(32, 90, 40, k_ch=k_ch, seed=17)
    arms, info = FLUID_AD_BUILDERS[model_name](tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    assert 0 < info["n_params"] <= 500_000
    assert set(arms.keys()) == {f"{model_name}_Max", f"{model_name}_Sum"}
    for va_sc, te_sc in arms.values():
        assert va_sc.shape == (sp["len_va"],) and va_sc.dtype == np.float32 and np.all(np.isfinite(va_sc))
        assert te_sc.shape == (sp["len_test"],) and te_sc.dtype == np.float32 and np.all(np.isfinite(te_sc))


@pytest.mark.parametrize("model_name", ["HelmholtzFluid", "SpectralNS", "BrenierFlow"])
def test_strict_causality_and_zero_xcal_leakage(model_name: str) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(32, 120, 80, k_ch=4, seed=5)
    fn = FLUID_AD_BUILDERS[model_name]
    arms_base, _ = fn(tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU)

    te_mut = te_w.copy()
    te_mut[50:] += 15.0
    arms_fut, _ = fn(tr_w, val_mon_w, post_w, te_mut, sp, k_ch=4, seed=42, device=CPU)

    post_cal_mut = post_w.copy()
    n_cal_w = sp["len_va"] // 2
    cal_start = sp["offset_va"]
    post_cal_mut[cal_start : cal_start + n_cal_w] += 20.0
    arms_cal, _ = fn(tr_w, val_mon_w, post_cal_mut, te_w, sp, k_ch=4, seed=42, device=CPU)

    for arm in arms_base:
        va_0, te_0 = arms_base[arm]
        _, te_fut = arms_fut[arm]
        va_cal, te_cal = arms_cal[arm]
        assert np.array_equal(te_0[:50], te_fut[:50]), f"{model_name}/{arm} failed future causality"
        assert np.array_equal(va_0[n_cal_w:], va_cal[n_cal_w:]), f"{model_name}/{arm} leaked X_cal into X_hold"
        assert np.array_equal(te_0, te_cal), f"{model_name}/{arm} leaked X_cal into X_test"


@pytest.mark.parametrize("cls_fn", [extract_classical_fluid64, extract_classical_spectral_h1])
def test_classical_controls_strict_causality_and_zero_xcal_leakage(cls_fn) -> None:
    tr_w, _, post_w, te_w, sp = _make_split(32, 120, 80, k_ch=4, seed=23)
    mean_tr = tr_w[:, -64:, :].mean(axis=(0, 1), keepdims=True)
    std_tr = np.maximum(tr_w[:, -64:, :].std(axis=(0, 1), keepdims=True), 0.05)

    def _run(pw: np.ndarray, tw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sel_o = cls_fn(pw[: sp["n_sel_w"]], mean_tr, std_tr)
        q_o = cls_fn(pw[sp["q_start"] : sp["q_end"]], mean_tr, std_tr)
        va_o = cls_fn(pw[sp["offset_va"] :], mean_tr, std_tr)
        te_o = cls_fn(tw, mean_tr, std_tr)
        sc = TailMatchedUnion(fusion="max").fit(sel_o["shock"], q_o["shock"], sel_o["state"], q_o["state"])
        return score_split_blocks(sc, va_o, te_o, sp["len_va"] // 2)

    va_0, te_0 = _run(post_w, te_w)
    te_mut = te_w.copy()
    te_mut[50:] += 15.0
    _, te_fut = _run(post_w, te_mut)

    pw_mut = post_w.copy()
    n_cal_w = sp["len_va"] // 2
    pw_mut[sp["offset_va"] : sp["offset_va"] + n_cal_w] += 20.0
    va_cal, te_cal = _run(pw_mut, te_w)

    assert np.array_equal(te_0[:50], te_fut[:50])
    assert np.array_equal(va_0[n_cal_w:], va_cal[n_cal_w:])
    assert np.array_equal(te_0, te_cal)


def _make_smooth_series(n_steps: int, k_ch: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float32)[:, None]
    phases = np.linspace(0.0, 1.5, k_ch, dtype=np.float32)[None, :]
    x = np.sin(2.0 * np.pi * t / 32.0 + phases) + 0.15 * rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    return x.astype(np.float32)


@pytest.mark.parametrize("model_name", ["HelmholtzFluid", "SpectralNS", "BrenierFlow"])
def test_dual_regime_sustained_plateau_and_localized_shock(model_name: str) -> None:
    w_len, k_ch = 128, 4
    nom_seq = _make_smooth_series(520, k_ch, seed=31)
    nom_w = np.lib.stride_tricks.sliding_window_view(nom_seq, w_len, axis=0).transpose(0, 2, 1).copy()
    tr_w = nom_w[:120]
    val_mon_w = nom_w[120:160]
    post_w = nom_w[160:340]

    # Stream A: 400-step +4 sigma sustained plateau
    plat_seq = _make_smooth_series(600 + w_len, k_ch, seed=32)
    plat_seq[200 + w_len :] += 4.0
    te_plat = np.lib.stride_tricks.sliding_window_view(plat_seq, w_len, axis=0).transpose(0, 2, 1)[:500].copy()

    # Stream B: localized 8-step turbulent shock burst
    shock_seq = _make_smooth_series(320 + w_len, k_ch, seed=33)
    burst = np.tile(np.array([5.0, -5.0], dtype=np.float32), 4)[:, None]
    shock_seq[180 + w_len : 188 + w_len] += burst
    te_shock = np.lib.stride_tricks.sliding_window_view(shock_seq, w_len, axis=0).transpose(0, 2, 1)[:260].copy()

    sp_plat = {"n_sel_w": 60, "q_start": 60, "q_end": 120, "offset_va": 120, "len_va": 60, "len_test": len(te_plat)}
    ext_p = FLUID_AD_EXTRACTORS[model_name](tr_w, val_mon_w, post_w, te_plat, sp_plat, k_ch=k_ch, seed=42, device=CPU)
    obs_p = ext_p["obs"]
    sc_max = TailMatchedUnion(fusion="max").fit(obs_p["sel"]["shock"], obs_p["q"]["shock"], obs_p["sel"]["state"], obs_p["q"]["state"])
    _, te_p_sc = score_split_blocks(sc_max, obs_p["va"], obs_p["te"], int(ext_p["n_cal_w"]))
    assert float(np.median(te_p_sc[-150:])) > 2.0 * max(float(np.median(te_p_sc[:80])), 1e-6), f"{model_name} absorbed plateau"

    sp_sh = {"n_sel_w": 60, "q_start": 60, "q_end": 120, "offset_va": 120, "len_va": 60, "len_test": len(te_shock)}
    ext_s = FLUID_AD_EXTRACTORS[model_name](tr_w, val_mon_w, post_w, te_shock, sp_sh, k_ch=k_ch, seed=42, device=CPU)
    obs_s = ext_s["obs"]
    sc_sh = TailMatchedUnion(mode="shock_only").fit(obs_s["sel"]["shock"], obs_s["q"]["shock"], obs_s["sel"]["state"], obs_s["q"]["state"])
    _, te_s_sc = score_split_blocks(sc_sh, obs_s["va"], obs_s["te"], int(ext_s["n_cal_w"]))
    assert float(np.max(te_s_sc[175:205])) > 2.0 * max(float(np.median(te_s_sc[:120])), 1e-6), f"{model_name} missed 8-step shock"


