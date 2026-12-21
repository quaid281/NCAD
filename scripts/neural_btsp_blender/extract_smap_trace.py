"""Extract 100% exact real numerical tensor traces from frozen TwoPopNeuralBTSPModel on SMAP:F-3."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.tnnls_revision.common_eval import _rate_threshold
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from src.models.neural_btsp import TwoPopNeuralBTSPModel


def _exact_instrumented_rollout(
    model: TwoPopNeuralBTSPModel,
    x_raw: np.ndarray,
    slice_start: int,
    slice_end: int,
) -> dict[str, np.ndarray]:
    """Run causal rollout mirroring `_btsp_rollout_numba` identically and capture full slice tensors."""
    y_ec3, y_base, phi_all = model._encode_ca3_batched(x_raw)
    lam_d, lam_p, lam_e, eta, theta, rho = model._btsp_params_numpy()
    w_max = float(model.w_max)
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]

    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd = np.zeros((k_ch,), dtype=np.float64)
    q = np.zeros((k_ch,), dtype=np.float64)
    w_pl = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_pl = np.zeros((k_ch,), dtype=np.float64)

    n_sl = slice_end - slice_start
    out_y = np.zeros((n_sl, k_ch), dtype=np.float32)
    out_phi = np.zeros((n_sl, k_ch, d_ca3), dtype=np.float32)
    out_dst = np.zeros((n_sl, k_ch), dtype=np.float32)
    out_dpl = np.zeros((n_sl, k_ch), dtype=np.float32)
    out_deff = np.zeros((n_sl, k_ch), dtype=np.float32)
    out_gamma = np.zeros((n_sl,), dtype=np.float32)
    out_vd = np.zeros((n_sl, k_ch), dtype=np.float32)
    out_vd_rms = np.zeros((n_sl,), dtype=np.float32)
    out_gplat = np.zeros((n_sl,), dtype=np.float32)
    out_wbtsp = np.zeros((n_sl, k_ch, d_ca3), dtype=np.float32)
    out_maxw = np.zeros((n_sl,), dtype=np.float32)

    all_deff = np.empty((n_steps, k_ch), dtype=np.float64)
    all_dst = np.empty((n_steps, k_ch), dtype=np.float64)

    for t in range(n_steps):
        d_st = y_ec3[t] - y_base[t]
        dy_pl = np.sum(w_pl * phi_all[t], axis=1) + b_pl
        d_pl = d_st - dy_pl
        n_st = float(np.dot(d_st, d_st))
        n_pl = float(np.dot(d_pl, d_pl))
        z_mix = 6.0 * (n_st - n_pl)
        mix_g = 1.0 if z_mix > 40.0 else (0.0 if z_mix < -40.0 else 1.0 / (1.0 + np.exp(-z_mix)))
        d_eff = (1.0 - mix_g) * d_st + mix_g * d_pl

        vd = lam_d * vd + (1.0 - lam_d) * d_eff
        e = lam_e[None, :] * e + (1.0 - lam_e[None, :]) * phi_all[t]
        vd_rms = float(np.sqrt(np.mean(vd * vd) + 1e-6))

        g_plat = 0.0
        if eta > 0.0 and t > 4:
            z_plat = 4.0 * (vd_rms - theta)
            g_plat = 1.0 if z_plat > 40.0 else (0.0 if z_plat < -40.0 else 1.0 / (1.0 + np.exp(-z_plat)))

        all_deff[t] = d_eff
        all_dst[t] = d_st

        if slice_start <= t < slice_end:
            i = t - slice_start
            out_y[i] = y_ec3[t]
            out_phi[i] = phi_all[t]
            out_dst[i] = d_st
            out_dpl[i] = d_pl
            out_deff[i] = d_eff
            out_gamma[i] = mix_g
            out_vd[i] = vd
            out_vd_rms[i] = vd_rms
            out_gplat[i] = g_plat
            out_wbtsp[i] = w_pl
            out_maxw[i] = float(max(np.max(np.abs(w_pl)), np.max(np.abs(b_pl))))

        if eta > 0.0 and t > 4:
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_pl)
            esq = np.sum(e * e, axis=1) + 1.0
            drv = (eta * (q[:, None] * e)) / esq[:, None]
            wdec = (1.0 - rho) * w_pl
            ap = np.where(drv > 0.0, drv / (1.0 + np.maximum(drv, 0.0)), 0.0)
            am = np.where(drv < 0.0, (-drv) / (1.0 + np.maximum(-drv, 0.0)), 0.0)
            w_pl = wdec + (w_max - wdec) * ap - (w_max + wdec) * am

            drvb = (eta * q) / esq
            bdec = (1.0 - rho) * b_pl
            apb = np.where(drvb > 0.0, drvb / (1.0 + np.maximum(drvb, 0.0)), 0.0)
            amb = np.where(drvb < 0.0, (-drvb) / (1.0 + np.maximum(-drvb, 0.0)), 0.0)
            b_pl = bdec + (w_max - bdec) * apb - (w_max + bdec) * amb

    assert model._whiten_pl is not None and model._whiten_nopl is not None
    wh_p, wh_n = model._whiten_pl, model._whiten_nopl
    s_pl_all = np.linalg.norm((all_deff - wh_p["mu_d"][None, :]) @ wh_p["w_d"], axis=1).astype(np.float32)
    s_no_all = np.linalg.norm((all_dst - wh_n["mu_d"][None, :]) @ wh_n["w_d"], axis=1).astype(np.float32)

    with torch.no_grad():
        m_off = (model.mix_w * model.off_diag).detach().cpu().numpy().astype(np.float32)
        w_base = model.w_base.detach().cpu().numpy().astype(np.float32)

    return {
        "y_t": out_y,
        "phi_t": out_phi,
        "d_st": out_dst,
        "d_pl": out_dpl,
        "d_eff": out_deff,
        "gamma_t": out_gamma,
        "vd": out_vd,
        "vd_rms": out_vd_rms,
        "g_plat": out_gplat,
        "w_btsp": out_wbtsp,
        "max_abs_w": out_maxw,
        "s_t": s_pl_all[slice_start:slice_end].astype(np.float32),
        "s_nopl": s_no_all[slice_start:slice_end].astype(np.float32),
        "s_pl_all": s_pl_all,
        "s_no_all": s_no_all,
        "m_off": m_off,
        "w_base": w_base,
        "theta_plat": np.float32(theta),
        "eta": np.float32(eta),
        "rho": np.float32(rho),
        "w_max": np.float32(w_max),
    }


def extract_smap_f3_trace(
    out_npz: Path = ROOT / "reports" / "animations" / "smap_f3_exact_trace.npz",
    seed: int = 42,
    pre_pad: int = 75,
    post_pad: int = 65,
) -> Path:
    """Fit frozen TwoPopNeuralBTSPModel on SMAP:F-3 and save verified real trace."""
    train, test, y = load_stream("SMAP", "F-3")
    sp = _split_nominal_5block_post(train, test)
    tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
    sel_end = int(sp["n_sel_w"])
    sel_w = post_w[max(0, sel_end - 2048) : sel_end]
    q_w = post_w[sp["q_start"] : sp["q_end"]]
    n_cal = len(va_w) // 2
    cal_w = va_w[:n_cal]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoPopNeuralBTSPModel(input_dim=int(train.shape[1])).to(device)
    tel = model.fit_two_phase(tr_w, sel_w, q_w, device, seed=seed)

    s_cal, _ = model.score_block(cal_w, enable_plasticity=True)
    s_te_ref, _ = model.score_block(te_w, enable_plasticity=True)
    s_cal_no, _ = model.score_block(cal_w, enable_plasticity=False)
    s_te_no_ref, _ = model.score_block(te_w, enable_plasticity=False)

    tau_995 = float(_rate_threshold(s_cal, 0.005))
    tau_nopl = float(_rate_threshold(s_cal_no, 0.005))

    y_tl = (y[W - 1 :] > 0.5).astype(np.int32)
    segs = _fast_segs(y_tl > 0.5)
    a0, a1 = segs[0]
    sl0 = max(0, a0 - pre_pad)
    sl1 = min(len(te_w), a1 + post_pad)

    x_te_pts = te_w[:, -1, :]
    data = _exact_instrumented_rollout(model, x_te_pts, sl0, sl1)

    # Exact verification against compiled Numba score_block
    max_diff_pl = float(np.max(np.abs(data["s_pl_all"] - s_te_ref)))
    max_diff_no = float(np.max(np.abs(data["s_no_all"] - s_te_no_ref)))
    if max_diff_pl > 1e-8 or max_diff_no > 1e-8:
        raise RuntimeError(f"Rollout mismatch: pl={max_diff_pl:.2e}, nopl={max_diff_no:.2e}")

    pauc_d = exact_pauc_er(data["s_pl_all"], y_tl > 0.5, segs)
    pauc5, pauc1 = float(pauc_d["exact_pauc_05"]), float(pauc_d["exact_pauc_01"])
    nom = ~(y_tl > 0.5)
    fpr_pl = float(np.mean(data["s_pl_all"][nom] > tau_995))
    fpr_no = float(np.mean(data["s_no_all"][nom] > tau_nopl))

    save_dict = {
        k: v for k, v in data.items() if k not in {"s_pl_all", "s_no_all"}
    }
    save_dict.update(
        {
            "t_indices": np.arange(sl0, sl1, dtype=np.int32),
            "y_true": y_tl[sl0:sl1].astype(np.int32),
            "anom_start": np.int32(a0),
            "anom_end": np.int32(a1),
            "tau_995": np.float32(tau_995),
            "tau_nopl": np.float32(tau_nopl),
            "pauc5": np.float32(pauc5),
            "pauc1": np.float32(pauc1),
            "fpr_pl": np.float32(fpr_pl),
            "fpr_no": np.float32(fpr_no),
            "stream_name": np.array("SMAP:F-3"),
        }
    )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_npz.with_name(f".{out_npz.stem}_{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_path, **save_dict)
    os.replace(tmp_path, out_npz)

    peak_i = int(np.argmax(data["s_t"]))
    print(
        f"Saved exact SMAP:F-3 trace -> {out_npz} (steps={sl1 - sl0}, anom=[{a0},{a1}), "
        f"rollout_err={max_diff_pl:.2e})"
    )
    print(
        f"  pAUC@5%={pauc5:.4f} | FPR(Plast)={100*fpr_pl:.2f}% vs FPR(NoPlast)={100*fpr_no:.2f}% | "
        f"eta={float(data['eta']):.4f} theta={float(data['theta_plat']):.4f} tau={tau_995:.2f}"
    )
    print(
        f"  Pre-anom (t={sl0+10}): s_t={data['s_t'][10]:.2f} s_nopl={data['s_nopl'][10]:.2f} "
        f"gamma={data['gamma_t'][10]:.3f} Vd_rms={data['vd_rms'][10]:.3f} g_plat={data['g_plat'][10]:.3f} maxW={data['max_abs_w'][10]:.2f}"
    )
    print(
        f"  Peak     (t={sl0+peak_i}): s_t={data['s_t'][peak_i]:.2f} s_nopl={data['s_nopl'][peak_i]:.2f} "
        f"gamma={data['gamma_t'][peak_i]:.3f} Vd_rms={data['vd_rms'][peak_i]:.3f} g_plat={data['g_plat'][peak_i]:.3f} maxW={data['max_abs_w'][peak_i]:.2f}"
    )
    print(
        f"  Recovery (t={sl1-10}): s_t={data['s_t'][-10]:.2f} s_nopl={data['s_nopl'][-10]:.2f} "
        f"gamma={data['gamma_t'][-10]:.3f} Vd_rms={data['vd_rms'][-10]:.3f} g_plat={data['g_plat'][-10]:.3f} maxW={data['max_abs_w'][-10]:.2f}"
    )
    return out_npz


if __name__ == "__main__":
    extract_smap_f3_trace()
