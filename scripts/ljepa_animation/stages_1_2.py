"""Zone 0 (Telemetry & Window Split), Stage 1 (Encoder & EMA), and Stage 2 (Predictor & ZCA)."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import bpy
import numpy as np

from .materials import (
    COL_AMBER,
    COL_CRIMSON,
    COL_CYAN,
    COL_TEAL,
    COL_VIOLET,
    MaterialBank,
    add_box,
    add_curve_tube,
    add_cylinder,
    add_label,
    add_sphere,
    keyframe_emission,
    keyframe_loc,
    keyframe_rot,
    keyframe_scale,
)

PulseSpec = Tuple[str, List[Tuple[float, float, float]], Sequence[float], int, int]


def build_zone0_telemetry(coll: bpy.types.Collection, bank: MaterialBank) -> List[PulseSpec]:
    """Build Zone 0: 3 telemetry ribbons (ch1-ch2 benign coupled drift, ch3 fault) + sliding window."""
    add_label("Zone0_Header", "0. Telemetry & Window Split", (-12.3, 1.5, 4.95), 0.36, bank.text_cyan, coll)
    add_label("Zone0_Sub", "320-step window -> C=256 context + S=64 target", (-12.3, 1.5, 4.50), 0.20, bank.text_white, coll)

    x_vals = np.linspace(-16.0, -8.8, 120)
    u = np.linspace(0.0, 1.0, 120)
    rng = np.random.default_rng(7)

    row_z = [2.95, 2.00, 1.05]
    row_labels = ["ch1 (benign)", "ch2 (benign)", "ch3 (fault)"]
    row_mats = [bank.cyan, bank.cyan, bank.crimson]
    row_label_mats = [bank.text_cyan, bank.text_cyan, bank.text_crimson]

    pulse_paths: List[PulseSpec] = []
    for r in range(3):
        jitter = 0.04 * rng.standard_normal(len(u))
        if r < 2:
            signal = 0.34 * (1.0 / (1.0 + np.exp(-14.0 * (u - 0.42))))
        else:
            signal = 0.68 * np.exp(-((u - 0.84) / 0.045) ** 2)
        pts = [(float(x), 0.0, float(row_z[r] + signal[i] + jitter[i])) for i, x in enumerate(x_vals)]
        add_curve_tube(f"Telemetry_ch{r+1}", pts, 0.042, row_mats[r], coll)
        add_label(
            f"Telemetry_lbl_{r+1}",
            row_labels[r],
            (-16.35, -0.1, row_z[r] + 0.10),
            0.20,
            row_label_mats[r],
            coll,
            align_x="RIGHT",
        )
        pulse_paths.append((f"Z0_ch{r+1}", pts[::6], COL_CRIMSON if r == 2 else COL_CYAN, 1, 280))

    add_label("Zone0_DriftNote", "Benign coupled drift", (-13.1, -0.4, 3.55), 0.18, bank.text_cyan, coll)
    add_label("Zone0_FaultNote", "Localized fault spike", (-9.7, -0.4, 2.05), 0.18, bank.text_crimson, coll)

    # Sliding window frame (slides smoothly during frames 120..210)
    win_ctx = add_box("Window_Ctx_256", (-12.9, 0.0, 2.05), (4.5, 0.95, 2.65), bank.glass_cyan, coll, bevel=0.04)
    win_tgt = add_box("Window_Tgt_64", (-9.75, 0.0, 2.05), (1.55, 0.95, 2.65), bank.glass_amber, coll, bevel=0.04)
    lbl_ctx = add_label("Lbl_Ctx_256", "Context (C=256)", (-12.9, -0.78, 0.22), 0.21, bank.text_cyan, coll)
    lbl_tgt = add_label("Lbl_Tgt_64", "Target (S=64)", (-9.75, -0.82, 0.16), 0.21, bank.text_amber, coll)

    for obj, base_x in ((win_ctx, -12.9), (win_tgt, -9.75), (lbl_ctx, -12.9), (lbl_tgt, -9.75)):
        keyframe_loc(obj, 1, (base_x - 1.4, obj.location.y, obj.location.z))
        keyframe_loc(obj, 115, (base_x - 1.4, obj.location.y, obj.location.z))
        keyframe_loc(obj, 210, (base_x, obj.location.y, obj.location.z))

    # Three nested target prefix brackets: S1=16, S2=32, S3=64 (staggered vertically so labels never overlap)
    prefix_specs = [
        ("Prefix_S16", -10.30, 0.42, 0.62, 0.88),
        ("Prefix_S32", -10.10, 0.80, 0.56, 0.64),
        ("Prefix_S64", -9.75, 1.52, 0.50, 0.40),
    ]
    for idx, (pname, px, pw, py_off, pz) in enumerate(prefix_specs):
        pmat = bank.emissive(f"Mat_{pname}", COL_AMBER, strength=1.2)
        pbox = add_box(pname, (px, -py_off, pz), (pw, 0.06, 0.08), pmat, coll, bevel=0.01)
        add_label(f"{pname}_Lbl", f"S={16 * (2 ** idx)}", (px + 0.5 * pw + 0.14, -py_off - 0.05, pz), 0.14, bank.text_amber, coll, align_x="LEFT")
        f_on = 215 + idx * 18
        keyframe_emission(pmat, 1, 0.8, COL_AMBER)
        keyframe_emission(pmat, f_on - 8, 0.8, COL_AMBER)
        keyframe_emission(pmat, f_on, 4.2, COL_AMBER)
        keyframe_emission(pmat, f_on + 24, 1.8, COL_AMBER)
        keyframe_scale(pbox, f_on - 8, (1.0, 1.0, 1.0))
        keyframe_scale(pbox, f_on, (1.06, 1.35, 1.35))
        keyframe_scale(pbox, f_on + 20, (1.0, 1.0, 1.0))

    return pulse_paths


def build_stage1_and_stage2(coll: bpy.types.Collection, bank: MaterialBank) -> List[PulseSpec]:
    """Build Stage 1 (rFFT + 4 TCN blocks + Tap + EMA + Latent Sphere) & Stage 2 (Predictor + ZCA)."""
    pulse_paths: List[PulseSpec] = []

    # ------------------------------------------------------------------
    # Stage 1 Header & Multiscale Context Encoder E_theta (Y = 0)
    # ------------------------------------------------------------------
    add_label("Stage1_Header", "1. Multiscale Encoder & EMA", (-3.1, 1.8, 4.95), 0.36, bank.text_cyan, coll)
    add_label("Stage1_Sub", "4-Shell rFFT -> Dilated Causal TCN (d=1,2,4,8) + Tap Skip -> Unit Sphere (D=32)", (-3.1, 1.8, 4.50), 0.19, bank.text_white, coll)

    # rFFT 4-shell dyadic prism (X = -6.8)
    add_box("RFFT_Prism", (-6.8, 0.0, 2.05), (1.15, 1.25, 2.45), bank.glass_cyan, coll, bevel=0.04)
    add_label("RFFT_Lbl", "4-Shell rFFT\nDyadic Stem", (-6.8, -0.75, 0.55), 0.20, bank.text_cyan, coll)
    for j in range(4):
        fz = 1.20 + j * 0.55
        freq = 1.2 + j * 1.4
        xs_f = np.linspace(-7.25, -6.35, 28)
        f_pts = [(float(x), 0.0, float(fz + 0.12 * math.sin(freq * (x + 7.25) * 3.0))) for x in xs_f]
        add_curve_tube(f"RFFT_Band_{j+1}", f_pts, 0.025, bank.cyan if j < 3 else bank.amber, coll)

    # 4 Causal Dilated TCN blocks (d = 1, 2, 4, 8)
    tcn_xs = [-4.8, -3.6, -2.4, -1.2]
    dilations = [1, 2, 4, 8]
    for idx, (tx, dil) in enumerate(zip(tcn_xs, dilations)):
        t_mat = bank.glass(f"Mat_TCN_{idx}", COL_CYAN, alpha=0.22)
        blk = add_box(f"TCN_Block_d{dil}", (tx, 0.0, 2.0), (0.82, 1.05, 1.90), t_mat, coll, bevel=0.04)
        add_label(f"TCN_Lbl_d{dil}", f"TCN d={dil}", (tx, -0.62, 0.72), 0.19, bank.text_cyan, coll)
        f_hit = 290 + idx * 24
        keyframe_emission(t_mat, 1, 0.20, COL_CYAN)
        keyframe_emission(t_mat, f_hit - 10, 0.20, COL_CYAN)
        keyframe_emission(t_mat, f_hit, 1.65, COL_CYAN)
        keyframe_emission(t_mat, f_hit + 24, 0.30, COL_CYAN)
        keyframe_scale(blk, f_hit - 10, (1.0, 1.0, 1.0))
        keyframe_scale(blk, f_hit, (1.06, 1.06, 1.06))
        keyframe_scale(blk, f_hit + 20, (1.0, 1.0, 1.0))

    # Main encoder backbone rail & shallow-tap skip conduit (t0, t1, t2 -> tap_net)
    backbone_pts = [(-8.8, 0.0, 2.05), (-6.8, 0.0, 2.05), (-4.8, 0.0, 2.0), (-3.6, 0.0, 2.0), (-2.4, 0.0, 2.0), (-1.2, 0.0, 2.0), (0.6, 0.0, 2.2)]
    add_curve_tube("Stage1_Backbone_Rail", backbone_pts, 0.032, bank.cyan_soft, coll)
    pulse_paths.append(("S1_CtxFlow", backbone_pts, COL_CYAN, 250, 440))

    tap_pts = [(-6.1, 0.0, 2.95), (-4.8, 0.0, 3.45), (-3.0, 0.0, 3.45), (-1.2, 0.0, 3.10), (0.1, 0.0, 2.45)]
    add_curve_tube("Stage1_TapSkip_Rail", tap_pts, 0.026, bank.teal, coll)
    add_label("TapSkip_Lbl", "Shallow-Tap Skip (t0, t1, t2)", (-4.4, -0.2, 3.68), 0.18, bank.text_teal, coll)

    # Parallel EMA Target Encoder E_phi lane (Y = +2.8)
    add_box("EMA_Target_Encoder", (-3.0, 2.8, 2.0), (5.2, 1.05, 1.50), bank.glass_violet, coll, bevel=0.05)
    add_label("EMA_Lbl", "Target Encoder E_phi (EMA 0.996 | stop-grad)", (-1.8, 2.80, 3.68), 0.19, bank.text_violet, coll)
    ema_rail = [(-8.8, 0.5, 2.05), (-7.0, 2.8, 2.0), (-3.0, 2.8, 2.0), (2.2, 2.8, 2.15), (5.9, 2.55, 2.35)]
    add_curve_tube("EMA_Backbone_Rail", ema_rail, 0.028, bank.violet, coll)
    pulse_paths.append(("S1_EmaFlow", ema_rail, COL_VIOLET, 270, 520))

    # EMA weight sync bridges from E_theta -> E_phi + stop-grad ring
    for idx, bx in enumerate([-4.5, -3.0, -1.5]):
        sync_pts = [(bx, 0.55, 2.0), (bx, 1.65, 2.35), (bx, 2.25, 2.0)]
        add_curve_tube(f"EMA_Sync_Bridge_{idx}", sync_pts, 0.018, bank.violet, coll)
        pulse_paths.append((f"S1_Sync_{idx}", sync_pts, COL_VIOLET, 310 + idx * 15, 450))
    add_cylinder("StopGrad_Ring", (0.2, 2.8, 2.10), 0.42, 0.08, bank.violet, coll, rot=(0.0, math.radians(90), 0.0))

    # Stage 1 Output: D=32 Latent Unit Sphere (X = +0.6, Y = 0.0, Z = 2.2)
    add_sphere("Latent_Unit_Sphere", (0.6, 0.0, 2.2), 1.05, bank.wire_sphere, coll, segments=20, rings=12, wireframe=True, wire_thickness=0.014)
    add_label("Latent_Sphere_Lbl", "D=32 Latent Sphere\n(Centroid Subtract + LN)", (0.6, -1.15, 0.72), 0.19, bank.text_cyan, coll)

    z_ctx_pt = add_sphere("Latent_z_ctx", (0.15, -0.25, 2.0), 0.14, bank.cyan, coll)
    keyframe_loc(z_ctx_pt, 1, (0.05, -0.35, 1.65))
    keyframe_loc(z_ctx_pt, 370, (0.05, -0.35, 1.65))
    keyframe_loc(z_ctx_pt, 425, (1.18, -0.42, 2.65))

    # ------------------------------------------------------------------
    # Stage 2: Multi-Horizon Predictor & Resolvent ZCA Whitening
    # ------------------------------------------------------------------
    add_label("Stage2_Header", "2. Parallel Predictor & ZCA Whitening", (6.2, 1.8, 4.95), 0.36, bank.text_amber, coll)
    add_label("Stage2_Sub", "3 Horizon Tokens (p16, p32, p64) -> Residuals -> Damped Resolvent Omega^(1/2)", (6.2, 1.8, 4.50), 0.19, bank.text_white, coll)

    # Shared LaminarLatentPredictor prism (X = +3.5)
    add_box("Predictor_Prism", (3.5, 0.0, 2.2), (1.35, 1.45, 2.15), bank.glass_amber, coll, bevel=0.05)
    add_label("Predictor_Lbl", "Shared MLP Predictor\n(Skip + LayerNorm)", (3.5, -0.85, 0.72), 0.19, bank.text_amber, coll)

    z_ctx_to_pred = [(1.18, -0.42, 2.65), (2.3, -0.15, 2.35), (3.5, 0.0, 2.2)]
    add_curve_tube("Stage2_Pred_Input_Rail", z_ctx_to_pred, 0.028, bank.cyan, coll)
    pulse_paths.append(("S2_PredIn", z_ctx_to_pred, COL_CYAN, 420, 520))

    # 3 horizon tokens feeding predictor + 3 parallel pred vs target pairs at X = +6.0
    h_offsets = [(0.0, -0.55, 2.85, "p16"), (0.0, 0.0, 2.20, "p32"), (0.0, 0.55, 1.55, "p64")]
    for idx, (_, hy, hz, hname) in enumerate(h_offsets):
        tok = add_sphere(f"Horizon_Token_{hname}", (2.45, hy, hz), 0.12, bank.amber, coll)
        add_label(f"Token_Lbl_{hname}", hname, (2.45, hy - 0.18, hz + 0.24), 0.15, bank.text_amber, coll)
        keyframe_loc(tok, 435, (2.45, hy, hz))
        keyframe_loc(tok, 480, (3.45, hy * 0.5, hz))
        keyframe_loc(tok, 520, (2.45, hy, hz))

        # Predicted point (amber) vs EMA Target point (violet) + residual bridge
        pred_pos = (5.9, hy - 0.18, hz)
        tgt_pos = (5.9, hy + 0.42, hz + 0.22)
        add_sphere(f"Pred_Z_{hname}", pred_pos, 0.14, bank.amber, coll)
        add_sphere(f"Tgt_Z_{hname}", tgt_pos, 0.14, bank.violet, coll)
        res_pts = [pred_pos, tgt_pos]
        add_curve_tube(f"Residual_Vec_{hname}", res_pts, 0.026, bank.crimson if idx == 0 else bank.teal, coll)

        pred_rail = [(3.5, 0.0, 2.2), (4.7, hy * 0.6, hz), pred_pos]
        add_curve_tube(f"Pred_Branch_{hname}", pred_rail, 0.022, bank.amber, coll)
        pulse_paths.append((f"S2_PredOut_{hname}", pred_rail, COL_AMBER, 470 + idx * 12, 590))

    add_label("Pred_Vs_Tgt_Lbl", "Predicted z_hat vs EMA z_tgt\n(M=3 Horizons)", (5.9, -0.85, 0.72), 0.19, bank.text_white, coll)

    # Resolvent ZCA Whitening Morph (X = +8.8, Y = 0.0, Z = 2.2)
    zca_center = (8.8, 0.0, 2.2)
    zca_hull = add_sphere("ZCA_Covariance_Morph", zca_center, 0.95, bank.glass_teal, coll, segments=24, rings=16)
    zca_wire = add_sphere("ZCA_Wire_Morph", zca_center, 0.97, bank.wire_sphere, coll, segments=18, rings=12, wireframe=True, wire_thickness=0.012)
    add_label("ZCA_Lbl", "Resolvent ZCA Whitening\nEllipsoid -> Isotropic Sphere", (8.8, -1.10, 0.72), 0.19, bank.text_teal, coll)

    # Animate ellipsoid (tilted, stretched) -> isotropic unit sphere over frames 510..625
    for obj in (zca_hull, zca_wire):
        keyframe_scale(obj, 1, (1.65, 0.55, 0.72))
        keyframe_rot(obj, 1, (math.radians(18), math.radians(-26), math.radians(22)))
        keyframe_scale(obj, 515, (1.65, 0.55, 0.72))
        keyframe_rot(obj, 515, (math.radians(18), math.radians(-26), math.radians(22)))
        keyframe_scale(obj, 620, (1.0, 1.0, 1.0))
        keyframe_rot(obj, 620, (0.0, 0.0, 0.0))

    # Healthy cloud points inside ellipsoid & crimson fault outlier outside sphere
    cloud_rng = np.random.default_rng(42)
    for k in range(14):
        v = cloud_rng.normal(size=3)
        v = v / (np.linalg.norm(v) + 1e-6) * float(cloud_rng.uniform(0.25, 0.75))
        pt = add_sphere(f"ZCA_CloudPt_{k}", (8.8 + v[0] * 1.4, v[1] * 0.45, 2.2 + v[2] * 0.6), 0.055, bank.teal, coll, segments=12, rings=8)
        keyframe_loc(pt, 515, (8.8 + v[0] * 1.4, v[1] * 0.45, 2.2 + v[2] * 0.6))
        keyframe_loc(pt, 620, (8.8 + v[0] * 0.85, v[1] * 0.85, 2.2 + v[2] * 0.85))

    fault_out = add_sphere("ZCA_Fault_Outlier", (9.65, -0.55, 3.25), 0.12, bank.crimson, coll)
    add_curve_tube("ZCA_Fault_Vec", [zca_center, (9.65, -0.55, 3.25)], 0.025, bank.crimson, coll)
    add_label("ZCA_Fault_Lbl", "Fault Outlier", (9.85, -0.65, 3.55), 0.16, bank.text_crimson, coll)
    keyframe_scale(fault_out, 515, (0.85, 0.85, 0.85))
    keyframe_scale(fault_out, 620, (1.25, 1.25, 1.25))

    # Rail from Stage 2 ZCA -> Stage 3 Monitor Matrix
    s2_to_s3 = [(9.7, 0.0, 2.2), (10.7, 0.0, 1.9), (11.7, 0.0, 1.6)]
    add_curve_tube("Stage2_to_Stage3_Rail", s2_to_s3, 0.030, bank.teal, coll)
    pulse_paths.append(("S2_to_S3", s2_to_s3, COL_TEAL, 600, 720))

    return pulse_paths
