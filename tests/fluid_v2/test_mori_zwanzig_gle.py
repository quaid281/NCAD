"""CPU-only unit tests for Candidate 1: `MoriZwanzigGLE` (`src/models/fluid_v2/mori_zwanzig_gle.py`)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.fluid_v2.mori_zwanzig_gle import (
    MAX_PARAMS,
    VALID_ABLATIONS,
    CayleyCrouzeixOperator,
    MoriZwanzigGLE,
    PronyMemoryKernel,
    compute_safe_scaler,
    fit_and_score_stream,
)

CPU = torch.device("cpu")


def _make_split(
    n_tr: int,
    n_post: int,
    n_te: int,
    k_ch: int,
    w_len: int = 96,
    seed: int = 42,
    n_dormant: int = 0,
):
    rng = np.random.default_rng(seed)
    tr_w = rng.normal(0.0, 1.0, size=(n_tr, w_len, k_ch)).astype(np.float32)
    val_mon_w = rng.normal(0.0, 1.0, size=(max(12, n_tr // 3), w_len, k_ch)).astype(np.float32)
    post_w = rng.normal(0.0, 1.0, size=(n_post, w_len, k_ch)).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(n_te, w_len, k_ch)).astype(np.float32)
    if n_dormant > 0 and n_dormant < k_ch:
        tr_w[:, :, -n_dormant:] = 0.0
        val_mon_w[:, :, -n_dormant:] = 0.0
        post_w[:, :, -n_dormant:] = 0.0
        te_w[:, :, -n_dormant:] = 0.0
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


def test_prony_kernel_structural_invariants_and_exact_causal_conv() -> None:
    torch.manual_seed(7)
    kernel = PronyMemoryKernel(num_modes=8).to(CPU)
    # Extreme negative raw damping still satisfies gamma_j >= 0.02 structurally
    with torch.no_grad():
        kernel.gamma_raw.fill_(-50.0)
    assert torch.all(kernel.gamma >= 0.02 - 1e-7)

    # Restore default positive spectrum and verify rFFT matches explicit causal convolution
    kernel = PronyMemoryKernel(num_modes=6).to(CPU)
    s_len = 40
    q = torch.randn(3, s_len, 6, device=CPU)
    m_fft = kernel(q)
    k_re, k_im = kernel.kernel_re_im(s_len, CPU)
    assert torch.all(torch.sqrt(k_re ** 2 + k_im ** 2).sum(dim=0) <= 1.0 + 1e-6)

    q64 = q.double()
    ref_re = torch.zeros_like(q64)
    ref_im = torch.zeros_like(q64)
    for t in range(s_len):
        # sum_{tau=0}^{t} k[tau] * q[t - tau]
        q_rev = torch.flip(q64[:, : t + 1, :], dims=[1])
        ref_re[:, t, :] = (q_rev * k_re[: t + 1, :].unsqueeze(0)).sum(dim=1)
        ref_im[:, t, :] = (q_rev * k_im[: t + 1, :].unsqueeze(0)).sum(dim=1)
    ref = torch.cat([ref_re, ref_im], dim=-1).float()
    assert torch.allclose(m_fft, ref, atol=1e-5, rtol=1e-5)


def test_cayley_crouzeix_strict_contractivity() -> None:
    torch.manual_seed(11)
    op = CayleyCrouzeixOperator(dim=16).to(CPU)
    for scale, d_init in ((1.0, -2.0), (10.0, -20.0), (0.1, 3.0)):
        with torch.no_grad():
            op.skew_raw.normal_(0.0, scale)
            op.d_raw.fill_(d_init)
        w = op.matrix()
        sigma_max = float(torch.linalg.matrix_norm(w, ord=2).item())
        rho = float(torch.linalg.eigvals(w).abs().max().item())
        assert sigma_max < 1.0, f"Expected ||W||_2 < 1.0, got {sigma_max}"
        assert rho < 1.0, f"Expected rho(W) < 1.0, got {rho}"


@pytest.mark.parametrize("ablation", VALID_ABLATIONS)
def test_exact_plus15_sigma_shift_invariance(ablation: str) -> None:
    torch.manual_seed(13)
    k_ch = 9
    model = MoriZwanzigGLE(k_ch=k_ch, s_len=128, d_model=16, n_layers=2, ablation=ablation).to(CPU)
    rng = np.random.default_rng(13)
    tr_w = rng.normal(0.0, 1.0, size=(48, 128, k_ch)).astype(np.float32)
    mean_tr, std_tr = compute_safe_scaler(tr_w)
    model.set_scaler(mean_tr, std_tr)
    model.fit_fluct_ref(tr_w, device=CPU)
    model.fit_whitener(tr_w, device=CPU)
    model.eval()

    x = torch.from_numpy(rng.normal(0.0, 1.0, size=(8, 128, k_ch)).astype(np.float32))
    shift_unif = torch.full((1, 1, k_ch), 15.0, dtype=torch.float32)
    shift_het = torch.from_numpy((15.0 * rng.uniform(0.5, 2.0, size=(1, 1, k_ch))).astype(np.float32))

    with torch.inference_mode():
        sc0 = model.score_batch(x)
        sc_u = model.score_batch(x + shift_unif)
        sc_h = model.score_batch(x + shift_het)

    diff_u = float((sc0 - sc_u).abs().max().item())
    diff_h = float((sc0 - sc_h).abs().max().item())
    assert diff_u <= 1e-5, f"{ablation}: uniform +15 sigma diff {diff_u:.3e} > 1e-5"
    assert diff_h <= 1e-5, f"{ablation}: heterogeneous +15..30 sigma diff {diff_h:.3e} > 1e-5"


def test_strict_causality_and_zero_target_leakage() -> None:
    torch.manual_seed(17)
    s_len, k_ch = 128, 6
    model = MoriZwanzigGLE(k_ch=k_ch, s_len=s_len, d_model=16, n_layers=2, ablation="full").to(CPU)
    model.eval()

    x = torch.randn(4, s_len, k_ch, device=CPU)
    cin0 = model._causal_inputs(x)
    ctx_end = int(cin0["ctx_end"].item())

    for cutoff in (31, ctx_end - 1, s_len - 10):
        x_pert = x.clone()
        x_pert[:, cutoff + 1 :, :] += 25.0
        with torch.inference_mode():
            cin_p = model._causal_inputs(x_pert)
            h0 = model.encode_memory(cin0["feat"])
            hp = model.encode_memory(cin_p["feat"])

        # Exact 0.0 future leakage in causal phase inputs
        for key in ("x_rel", "u", "v", "log_fluct", "feat"):
            max_diff = float((cin0[key][:, : cutoff + 1, :] - cin_p[key][:, : cutoff + 1, :]).abs().max().item())
            assert max_diff == 0.0, f"Leakage in {key} at cutoff={cutoff}: {max_diff:.3e}"

        # Exact 0.0 future leakage through float64 zero-padded rFFT Prony memory + Cayley blocks
        mem_diff = float((h0[:, : cutoff + 1, :] - hp[:, : cutoff + 1, :]).abs().max().item())
        assert mem_diff == 0.0, f"Future lookahead in memory state at cutoff={cutoff}: {mem_diff:.3e}"

    # Verify target-tail perturbation produces exact 0.0 leakage into context-prefix mean
    x_tgt_pert = x.clone()
    x_tgt_pert[:, ctx_end:, :] += 50.0
    with torch.inference_mode():
        cin_tp = model._causal_inputs(x_tgt_pert)
        # On target steps, u_tp - u0 must equal exactly +50.0 (meaning mu_causal did NOT change at all!)
        mu_shift = ((cin_tp["u"][:, ctx_end:, :] - cin0["u"][:, ctx_end:, :]) - 50.0).abs().max().item()
    assert float(mu_shift) <= 1e-5, f"Target leaked into prefix mean: {mu_shift:.3e}"


@pytest.mark.parametrize("k_ch", (1, 2, 9, 55))
def test_param_cap_and_finite_gradients_across_channels(k_ch: int) -> None:
    for ablation in VALID_ABLATIONS:
        torch.manual_seed(23)
        model = MoriZwanzigGLE(k_ch=k_ch, s_len=64, ablation=ablation).to(CPU)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < MAX_PARAMS, f"K={k_ch}, {ablation}: {n_params} >= {MAX_PARAMS}"
        if ablation == "zero_pred":
            assert n_params == 0
            continue

        x = torch.randn(6, 64, k_ch, device=CPU)
        model.train()
        loss = model.compute_loss(x)
        assert torch.isfinite(loss) and float(loss.item()) > 0.0
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"K={k_ch}, {ablation}: missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"K={k_ch}, {ablation}: non-finite grad for {name}"
            assert float(p.grad.abs().sum().item()) > 0.0, f"K={k_ch}, {ablation}: zero grad for {name}"

    # Verify capacity matching between full and plain_mlp
    p_full = sum(p.numel() for p in MoriZwanzigGLE(k_ch=k_ch, ablation="full").parameters())
    p_mlp = sum(p.numel() for p in MoriZwanzigGLE(k_ch=k_ch, ablation="plain_mlp").parameters())
    rel_gap = abs(p_full - p_mlp) / float(max(p_full, 1))
    assert rel_gap <= 0.05, f"K={k_ch}: plain_mlp capacity mismatch full={p_full} vs mlp={p_mlp}"


def test_two_sided_shock_and_flatline_detection_and_ridge_safety() -> None:
    torch.manual_seed(31)
    s_len, k_ch = 128, 4
    t = np.arange(s_len, dtype=np.float32)
    rng = np.random.default_rng(31)

    # Periodic normal telemetry on channels 0..2 + dormant constant channel 3 (SMAP/MSL style)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(64, 1, 3)).astype(np.float32)
    freqs = np.array([2.0 * np.pi / 24.0, 2.0 * np.pi / 32.0, 2.0 * np.pi / 16.0], dtype=np.float32)
    sig = np.sin(t[None, :, None] * freqs[None, None, :] + phases) + 0.05 * rng.normal(size=(64, s_len, 3)).astype(np.float32)
    dormant = np.zeros((64, s_len, 1), dtype=np.float32)
    tr_w = np.concatenate([sig, dormant], axis=-1)

    mean_tr, std_tr = compute_safe_scaler(tr_w)
    model = MoriZwanzigGLE(k_ch=k_ch, s_len=s_len, d_model=16, n_layers=1, ablation="full").to(CPU)
    model.set_scaler(mean_tr, std_tr)
    model.fit_fluct_ref(tr_w, device=CPU)

    x_tr = torch.from_numpy(tr_w)
    with torch.inference_mode():
        loss_init = float(model.val_loss(x_tr).item())

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    model.train()
    for _ in range(25):
        opt.zero_grad()
        loss = model.compute_loss(x_tr)
        loss.backward()
        opt.step()

    with torch.inference_mode():
        loss_after = float(model.val_loss(x_tr).item())
    assert loss_after < 0.75 * loss_init, f"Expected periodic learning: init={loss_init:.4f}, after={loss_after:.4f}"

    model.fit_whitener(tr_w, device=CPU)
    # Dormant channel 3 must NOT explode 20x relative to active channel 0 in ridge ZCA matrix
    for hi in range(len(model.horizons)):
        diag_zca = torch.diagonal(model.inc_zca[hi]).abs()
        ratio = float(diag_zca[3].item() / max(diag_zca[0].item(), 1e-6))
        assert ratio < 5.0, f"Dormant channel ZCA blowup at horizon {hi}: ratio={ratio:.2f}"

    # Verify symmetric detection of BOTH positive impulse shock AND flatline variance drop
    nom = x_tr[:8].clone()
    shock = nom.clone()
    shock[:, -12:, :3] += 3.5
    flatline = nom.clone()
    flatline[:, -24:, :3] = flatline[:, -25:-24, :3]

    with torch.inference_mode():
        s_nom = float(model.score_batch(nom).mean().item())
        s_shock = float(model.score_batch(shock).mean().item())
        s_flat = float(model.score_batch(flatline).mean().item())
    assert s_shock > 2.0 * s_nom, f"Shock failed to spike: nom={s_nom:.3f}, shock={s_shock:.3f}"
    assert s_flat > 1.5 * s_nom, f"Flatline failed to spike: nom={s_nom:.3f}, flat={s_flat:.3f}"


@pytest.mark.parametrize("k_ch,n_dormant", ((1, 0), (2, 0), (9, 0), (55, 50)))
def test_fit_and_score_stream_contract_and_no_nans(k_ch: int, n_dormant: int) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(
        n_tr=32, n_post=36, n_te=16, k_ch=k_ch, w_len=96, seed=42, n_dormant=n_dormant
    )
    scores, meta = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU, ablation="full")
    assert list(scores.keys()) == ["MoriZwanzigGLE"]
    va_s, te_s = scores["MoriZwanzigGLE"]
    assert va_s.dtype == np.float32 and te_s.dtype == np.float32
    assert len(va_s) == len(post_w[sp["offset_va"] :])
    assert len(te_s) == len(te_w)
    assert np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))
    assert 0 < int(meta["n_params"]) < MAX_PARAMS


@pytest.mark.parametrize("ablation", VALID_ABLATIONS)
def test_fit_and_score_stream_all_ablations_and_empty_te(ablation: str) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(n_tr=28, n_post=30, n_te=12, k_ch=5, w_len=80, seed=7)
    scores, meta = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=5, seed=7, device=CPU, ablation=ablation)
    expected_key = "MoriZwanzigGLE" if ablation == "full" else f"MoriZwanzigGLE_{ablation}"
    assert list(scores.keys()) == [expected_key]
    va_s, te_s = scores[expected_key]
    assert len(va_s) == len(post_w[sp["offset_va"] :]) and len(te_s) == len(te_w)
    assert np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))
    if ablation == "zero_pred":
        assert meta["n_params"] == 0.0
    else:
        assert 0.0 < meta["n_params"] < float(MAX_PARAMS)

    # Empty test array edge case
    empty_te = np.empty((0, 80, 5), dtype=np.float32)
    sc_e, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, empty_te, sp, k_ch=5, seed=7, device=CPU, ablation=ablation)
    assert len(sc_e[expected_key][1]) == 0


def test_zero_src_scoring_imports() -> None:
    src_path = Path(__file__).resolve().parents[2] / "src" / "models" / "fluid_v2" / "mori_zwanzig_gle.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("src.scoring"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("src.scoring"), f"Forbidden import from: {node.module}"
