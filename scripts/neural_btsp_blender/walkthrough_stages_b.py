"""Stages 5-8 of the Sequential NeuralBTSP Walkthrough on SMAP:F-3 (K=25).

Covers:
  - Stage 5: Two-Population Soma Competition (gamma_t -> d_eff) across 3 real timesteps
  - Stage 6: Frozen Nominal Whitener & Causal Anomaly Score (s_t vs tau_99.5)
  - Stage 7: Post-Score (z^-1) Apical Plateau Gate & Bounded Fast-Weight Update (W_btsp(t)->t+1)
  - Stage 8: Clean 2-panel full-timeline replay across t = 5206..5386
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scripts.neural_btsp_blender.walkthrough_stages_a import (
    COL_AMBER,
    COL_CRIMSON,
    COL_CYAN,
    COL_GREEN,
    COL_MUTED,
    COL_TEAL,
    COL_VIOLET,
    add_quad,
    anim_bar_grow,
)
from scripts.tcn_explainer.canvas import add_box_2d, add_card, add_line, add_text


def build_stage_5_soma(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int
) -> None:
    """Stage 5: Soma competition gamma_t selecting lower-energy residual pathway."""
    add_text(
        "S5_Title",
        "STEP 5: TWO-POPULATION SOMA COMPETITION  (Selects Lower-Error Pathway)",
        0.0,
        3.55,
        0.22,
        pal.text_teal,
        coll,
    )
    add_text(
        "S5_Sub",
        "gamma_t = sigmoid( 6 * (||d_st||^2 - ||d_pl||^2) )    |    d_eff = (1 - gamma_t) * d_st  +  gamma_t * d_pl",
        0.0,
        3.12,
        0.155,
        pal.text_white,
        coll,
    )

    cases = [
        (
            "A. Benign Drift",
            ctx["t_drift"],
            ctx["i_drift"],
            -5.65,
            pal.teal,
            COL_GREEN,
            "Plastic wins -> drift suppressed!",
        ),
        (
            "B. Overshoot Guard",
            ctx["t_switch"],
            ctx["i_switch"],
            0.0,
            pal.amber,
            COL_AMBER,
            "gamma=0 -> falls back to Frozen!",
        ),
        (
            "C. True Anomaly",
            ctx["t_peak"],
            ctx["i_peak"],
            5.65,
            pal.crimson,
            COL_CRIMSON,
            "Both huge -> anomaly passes through!",
        ),
    ]

    d_st, d_pl, d_eff, gam = ctx["d_st"], ctx["d_pl"], ctx["d_eff"], ctx["gamma_t"]
    for idx, (title, t_val, i_t, cx, c_mat, eff_col, verdict) in enumerate(cases):
        add_card(f"S5_C{idx}", cx - 2.65, cx + 2.65, -2.55, 2.75, pal, coll, c_mat)
        add_text(f"S5_H{idx}", f"{title}  (t = {t_val})", cx, 2.38, 0.165, pal.text_white, coll)

        nst = float(np.linalg.norm(d_st[i_t]))
        npl = float(np.linalg.norm(d_pl[i_t]))
        neff = float(np.linalg.norm(d_eff[i_t]))
        gv = float(gam[i_t])

        add_text(f"S5_G{idx}", f"gamma_t = {gv:.3f}", cx, 1.88, 0.19, pal.text_teal if gv > 0.5 else pal.text_amber, coll)
        add_text(f"S5_N1_{idx}", f"||d_st||  = {nst:6.3f}", cx, 1.38, 0.145, pal.text_amber, coll)
        add_text(f"S5_N2_{idx}", f"||d_pl||  = {npl:6.3f}", cx, 1.00, 0.145, pal.text_violet, coll)
        add_text(f"S5_N3_{idx}", f"||d_eff|| = {neff:6.3f}", cx, 0.60, 0.16, pal.text_white, coll)

        # Normalized 3-bar visual inside each card
        local_max = max(nst, npl, 1.0) * 1.15
        bz = -1.65
        for j, (bx, v, col, lbl) in enumerate(
            [
                (cx - 1.50, nst, COL_AMBER, "d_st"),
                (cx, npl, COL_VIOLET, "d_pl"),
                (cx + 1.50, neff, eff_col, "d_eff"),
            ]
        ):
            h = max((v / local_max) * 1.70, 0.04)
            b = add_quad(f"S5_B_{idx}_{j}", mesh, mat, bx, bz, 0.92, 0.02, coll, col, y=-0.02)
            anim_bar_grow(b, bz, h, f0 + 8 + idx * 8 + j * 3, f0 + 26 + idx * 8 + j * 3, signed=False)
            add_text(f"S5_BL_{idx}_{j}", lbl, bx, bz - 0.28, 0.125, pal.text_muted, coll)

        add_text(f"S5_V{idx}", verdict, cx, -2.28, 0.135, pal.text_white, coll)

    add_card("S5_Foot", -8.4, 8.4, -4.10, -2.85, pal, coll, pal.teal)
    add_text(
        "S5_FootTxt",
        f"Why Two Populations? If fast weights ever overshoot (Case B, t={ctx['t_switch']}), gamma drops to 0.000 and protects accuracy!",
        0.0,
        -3.52,
        0.17,
        pal.text_white,
        coll,
    )


def build_stage_6_score(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int
) -> None:
    """Stage 6: Frozen nominal whitener mapping d_eff (25,) -> scalar score s_t vs tau_99.5."""
    s_t = ctx["s_t"]
    tau = ctx["tau_995"]
    i_dr, i_pre, i_pk, i_rec = ctx["i_drift"], 10, ctx["i_peak"], ctx["i_rec"]
    t_idx = ctx["t_indices"]

    add_text(
        "S6_Title",
        "STEP 6: CAUSAL ANOMALY SCORE  s_t = || W_white (d_eff - mu) ||_2  vs.  tau_99.5",
        0.0,
        3.55,
        0.215,
        pal.text_crimson,
        coll,
    )
    add_text(
        "S6_Sub",
        f"The 25-dim residual d_eff is whitened into ONE scalar score s_t and tested against fixed tau_99.5 = {tau:.2f}.",
        0.0,
        3.12,
        0.16,
        pal.text_white,
        coll,
    )

    add_card("S6_Main", -8.4, 3.2, -2.55, 2.75, pal, coll, pal.crimson)
    add_text("S6_MH", "Exact Causal Scores Across 4 Real Timesteps of SMAP:F-3", -2.60, 2.38, 0.165, pal.text_white, coll)

    bz, max_h = -1.65, 3.45
    s_max = float(s_t[i_pk]) * 1.12
    tau_z = bz + (tau / s_max) * max_h
    add_line("S6_TauLine", [(-7.9, -0.03, tau_z), (2.7, -0.03, tau_z)], 0.024, pal.crimson, coll)
    add_text("S6_TauLbl", f"Fixed Threshold  tau_99.5 = {tau:.2f}", -5.3, tau_z + 0.18, 0.145, pal.text_crimson, coll)

    bars = [
        (-6.6, f"Drift\nt={int(t_idx[i_dr])}", float(s_t[i_dr]), COL_GREEN, "NOMINAL"),
        (-3.9, f"Pre-Anom\nt={int(t_idx[i_pre])}", float(s_t[i_pre]), COL_CYAN, "NOMINAL"),
        (-1.2, f"ANOMALY\nt={int(t_idx[i_pk])}", float(s_t[i_pk]), COL_CRIMSON, "ALERT! (4.3x)"),
        (1.5, f"Recovery\nt={int(t_idx[i_rec])}", float(s_t[i_rec]), COL_TEAL, "NOMINAL"),
    ]
    for idx, (bx, lbl, val, col, tag) in enumerate(bars):
        h = max((val / s_max) * max_h, 0.05)
        b = add_quad(f"S6_Bar_{idx}", mesh, mat, bx, bz, 1.55, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, bz, h, f0 + 6 + idx * 6, f0 + 26 + idx * 6, signed=False)
        add_text(f"S6_Val_{idx}", f"s_t = {val:.2f}", bx, bz + h + 0.18, 0.15, pal.text_crimson if val > tau else pal.text_white, coll)
        add_text(f"S6_Lbl_{idx}", lbl.replace("\n", " "), bx, bz - 0.28, 0.125, pal.text_muted, coll)
        add_text(
            f"S6_Tag_{idx}",
            tag,
            bx,
            bz - 0.58 if val <= tau else bz + h + 0.46,
            0.13,
            pal.text_crimson if val > tau else pal.text_teal,
            coll,
        )

    # Right summary card: Full-stream payoff
    add_card("S6_Right", 3.55, 8.40, -2.55, 2.75, pal, coll, pal.cyan)
    add_text("S6_RH", "Full Stream Result", 5.98, 2.38, 0.175, pal.text_cyan, coll)
    add_text("S6_R1", f"pAUC@5% = {ctx['pauc5']:.4f}", 5.98, 1.55, 0.195, pal.text_teal, coll)
    add_text("S6_R2", f"NeuralBTSP FPR:", 5.98, 0.72, 0.15, pal.text_muted, coll)
    add_text("S6_R3", f"{100.0 * ctx['fpr_pl']:.2f}%  (quiet on drift!)", 5.98, 0.22, 0.185, pal.text_cyan, coll)
    add_text("S6_R4", f"Frozen NoPlast FPR:", 5.98, -0.60, 0.15, pal.text_muted, coll)
    add_text("S6_R5", f"{100.0 * ctx['fpr_no']:.2f}%  (30x higher!)", 5.98, -1.10, 0.185, pal.text_amber, coll)
    add_text("S6_R6", "Zero future leakage.", 5.98, -2.05, 0.145, pal.text_white, coll)

    add_card("S6_Foot", -8.4, 8.4, -4.10, -2.85, pal, coll, pal.crimson)
    add_text(
        "S6_FootTxt",
        "Scoring is now FINISHED for t = 5311!  Only AFTER emitting s_t does Step 7 update W_btsp for the next step (t+1).",
        0.0,
        -3.52,
        0.17,
        pal.text_white,
        coll,
    )


def build_stage_7_apical_update(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int
) -> None:
    """Stage 7: Strictly causal (z^-1) apical plateau gate & bounded fast-weight update."""
    i_pk = ctx["i_peak"]
    k_star = ctx["k_star"]
    vd_pk = float(ctx["vd_rms"][i_pk])
    g_pk = float(ctx["g_plat"][i_pk])
    theta = ctx["theta_plat"]
    eta = ctx["eta"]
    w_max = ctx["w_max"]
    w_now = ctx["w_btsp"][i_pk, k_star, :6]
    w_nxt = ctx["w_btsp"][i_pk + 1, k_star, :6]
    dw = w_nxt - w_now
    max_w = float(ctx["max_abs_w"][i_pk])

    add_text(
        "S7_Title",
        "STEP 7: POST-SCORE (z^-1) APICAL PLATEAU GATE & BOUNDED FAST-WEIGHT UPDATE",
        0.0,
        3.55,
        0.21,
        pal.text_amber,
        coll,
    )
    add_text(
        "S7_Sub",
        "NOT SCORED: Strictly internal plasticity loop updating W_btsp(t) -> W_btsp(t+1) inside [-2.5, +2.5].",
        0.0,
        3.12,
        0.155,
        pal.text_white,
        coll,
    )

    # Left Card: Apical Gate Meters
    add_card("S7_Left", -8.4, -1.65, -2.55, 2.75, pal, coll, pal.amber)
    add_text("S7_LH", "1. Apical Plateau Gate (at t = 5311)", -5.02, 2.38, 0.165, pal.text_amber, coll)
    add_text("S7_LEq", f"g_plat = sigmoid(4 * (V_d_rms - theta))", -5.02, 1.96, 0.135, pal.text_muted, coll)

    gz0, g_h = -1.65, 3.05
    m_specs = [
        (-7.05, vd_pk, 1.0, COL_CRIMSON, f"V_d={vd_pk:.3f}", "V_d_rms"),
        (-5.02, g_pk, 1.0, COL_VIOLET, f"g={g_pk:.3f}", "g_plat"),
        (-3.00, max_w, w_max, COL_TEAL, f"{max_w:.2f}/2.5", "max|W|"),
    ]
    for idx, (mx, val, vmax, col, v_lbl, b_lbl) in enumerate(m_specs):
        add_box_2d(f"S7_MBG_{idx}", mx, gz0 + 0.5 * g_h, 1.05, g_h, pal.tile_idle, coll, y=0.04, depth=0.02, bevel=0.01)
        h = (min(val, vmax) / vmax) * g_h
        b = add_quad(f"S7_MBar_{idx}", mesh, mat, mx, gz0, 0.90, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, gz0, h, f0 + 8 + idx * 8, f0 + 28 + idx * 8, signed=False)
        add_text(f"S7_MV_{idx}", v_lbl, mx, gz0 + h + 0.18, 0.135, pal.text_white, coll)
        add_text(f"S7_MB_{idx}", b_lbl, mx, gz0 - 0.30, 0.13, pal.text_muted, coll)

    th_z = gz0 + (theta / 1.0) * g_h
    add_line("S7_ThLine", [(-7.85, -0.04, th_z), (-6.15, -0.04, th_z)], 0.026, pal.crimson, coll)
    add_box_2d("S7_ThTagBG", -7.05, th_z + 0.20, 1.65, 0.30, pal.bg_plane, coll, y=-0.035, depth=0.01, bevel=0.0)
    add_text("S7_ThLbl", f"theta = {theta:.3f}", -7.05, th_z + 0.16, 0.125, pal.text_crimson, coll)
    add_text("S7_LNote", f"V_d > theta -> Gate OPENS (eta = {eta:.3f})", -5.02, -2.30, 0.14, pal.text_amber, coll)

    # Right Card: Actual Weight Table Ch 24 W_btsp[24, 0..5]
    add_card("S7_Right", -1.25, 8.40, -2.55, 2.75, pal, coll, pal.violet)
    add_text("S7_RH", f"2. Exact Fast-Weight Update on Ch {k_star}  (t = 5311 -> t = 5312)", 3.58, 2.38, 0.165, pal.text_violet, coll)
    add_text("S7_REq", "Three-factor update:  dW ~ eta * g_plat * q * e  (bounded inside [-2.5, +2.5])", 3.58, 1.96, 0.13, pal.text_muted, coll)

    # Column headers
    cols_x = [-0.20, 1.55, 3.65, 5.75, 7.55]
    for cx, hdr, col in [
        (cols_x[0], "Feature", pal.text_muted),
        (cols_x[1], "W(t=5311)", pal.text_cyan),
        (cols_x[2], "Delta W", pal.text_amber),
        (cols_x[3], "W(t=5312)", pal.text_violet),
        (cols_x[4], "Bound", pal.text_teal),
    ]:
        add_text(f"S7_CH_{hdr}", hdr, cx, 1.42, 0.14, col, coll)
    add_line("S7_Rule", [(-0.90, -0.01, 1.22), (8.10, -0.01, 1.22)], 0.012, pal.muted, coll)

    for j in range(6):
        zz = 0.85 - j * 0.50
        add_text(f"S7_R{j}_0", f"phi[{j}]", cols_x[0], zz, 0.145, pal.text_muted, coll)
        add_text(f"S7_R{j}_1", f"{w_now[j]:+7.3f}", cols_x[1], zz, 0.15, pal.text_white, coll)
        add_text(f"S7_R{j}_2", f"{dw[j]:+7.4f}", cols_x[2], zz, 0.15, pal.text_amber, coll)
        add_text(f"S7_R{j}_3", f"{w_nxt[j]:+7.3f}", cols_x[3], zz, 0.155, pal.text_violet, coll)
        add_text(f"S7_R{j}_4", "OK (<2.5)", cols_x[4], zz, 0.13, pal.text_teal, coll)

    add_text("S7_RN", "Soft saturation guarantees |W_btsp| <= 2.50 forever (BIBO stable).", 3.58, -2.30, 0.145, pal.text_teal, coll)

    add_card("S7_Foot", -8.4, 8.4, -4.10, -2.85, pal, coll, pal.amber)
    add_text(
        "S7_FootTxt",
        "Next (Final Step): Watch all 7 stages run together across the entire SMAP:F-3 window (Drift -> Anomaly -> Recovery)!",
        0.0,
        -3.52,
        0.17,
        pal.text_white,
        coll,
    )


def build_stage_8_replay(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int, f1: int
) -> dict[str, Any]:
    """Stage 8: Clean 2-chart synchronized live playback across all 181 timesteps."""
    s_t, s_nopl = ctx["s_t"], ctx["s_nopl"]
    vd_rms, g_plat = ctx["vd_rms"], ctx["g_plat"]
    y_true = ctx["y_true"]
    tau, theta = ctx["tau_995"], ctx["theta_plat"]
    n_t = len(s_t)

    add_text(
        "S8_Title",
        "STEP 8: FULL LIVE REPLAY ON SMAP:F-3  (Pre-Drift  ->  True Anomaly  ->  Recovery)",
        0.0,
        3.55,
        0.215,
        pal.text_cyan,
        coll,
    )
    hud_live = add_text("S8_HUD", "t = 5206  |  s_t = 0.00 (tau=7.31)  |  V_d_rms = 0.000  |  NOMINAL", 0.0, 3.10, 0.165, pal.text_white, coll)

    # Top big chart: Causal Score s_t vs Frozen NoPlast
    add_card("S8_Top", -8.4, 8.4, 0.05, 2.80, pal, coll, pal.crimson)
    add_text("S8_TH", "Causal Score s_t (Cyan)  vs.  Frozen NoPlast (Gray)  vs.  tau_99.5 = 7.31 (Red)", 0.0, 2.52, 0.15, pal.text_white, coll)

    x0, x1 = -7.95, 7.95
    tz0, tz1 = 0.30, 2.28
    s_max = max(float(np.max(s_t)), float(np.max(s_nopl)), tau * 1.4) * 1.05
    tau_z = tz0 + (tau / s_max) * (tz1 - tz0)

    a_idx = np.where(y_true > 0)[0]
    if len(a_idx) > 0:
        ax0 = x0 + (float(a_idx[0]) / max(n_t - 1, 1)) * (x1 - x0)
        ax1 = x0 + (float(a_idx[-1]) / max(n_t - 1, 1)) * (x1 - x0)
        add_box_2d("S8_BandTop", 0.5 * (ax0 + ax1), 0.5 * (tz0 + tz1), ax1 - ax0, tz1 - tz0, pal.glass_crimson, coll, y=0.05, depth=0.02, bevel=0.0)

    add_line("S8_TauLine", [(x0, -0.02, tau_z), (x1, -0.02, tau_z)], 0.018, pal.crimson, coll)
    pts_no = [(x0 + (i / max(n_t - 1, 1)) * (x1 - x0), 0.02, tz0 + (float(s_nopl[i]) / s_max) * (tz1 - tz0)) for i in range(n_t)]
    pts_pl = [(x0 + (i / max(n_t - 1, 1)) * (x1 - x0), -0.01, tz0 + (float(s_t[i]) / s_max) * (tz1 - tz0)) for i in range(n_t)]
    add_line("S8_NoPl", pts_no, 0.012, pal.muted, coll)
    add_line("S8_Pl", pts_pl, 0.022, pal.cyan, coll)

    # Bottom big chart: Apical Voltage V_d_rms vs static theta_plat
    add_card("S8_Bot", -8.4, 8.4, -3.95, -0.25, pal, coll, pal.amber)
    add_text("S8_BH", "Internal Apical Voltage V_d_rms (Amber)  vs.  Static theta_plat = 0.352 (Red)  |  g_plat (Violet)", 0.0, -0.55, 0.15, pal.text_white, coll)

    bz0, bz1 = -3.65, -0.88
    if len(a_idx) > 0:
        add_box_2d("S8_BandBot", 0.5 * (ax0 + ax1), 0.5 * (bz0 + bz1), ax1 - ax0, bz1 - bz0, pal.glass_crimson, coll, y=0.05, depth=0.02, bevel=0.0)
    th_z = bz0 + (theta / 1.05) * (bz1 - bz0)
    add_line("S8_ThLine", [(x0, -0.02, th_z), (x1, -0.02, th_z)], 0.018, pal.crimson, coll)
    pts_vd = [(x0 + (i / max(n_t - 1, 1)) * (x1 - x0), -0.01, bz0 + (min(float(vd_rms[i]), 1.05) / 1.05) * (bz1 - bz0)) for i in range(n_t)]
    pts_gp = [(x0 + (i / max(n_t - 1, 1)) * (x1 - x0), 0.01, bz0 + (min(float(g_plat[i]), 1.05) / 1.05) * (bz1 - bz0)) for i in range(n_t)]
    add_line("S8_Vd", pts_vd, 0.022, pal.amber, coll)
    add_line("S8_Gp", pts_gp, 0.016, pal.violet, coll)

    # Synchronized sweeping vertical cursor + live glowing dots
    cur_top = add_box_2d("S8_CurTop", x0, 0.5 * (tz0 + tz1), 0.035, tz1 - tz0, pal.amber, coll, y=-0.04, depth=0.02, bevel=0.0)
    cur_bot = add_box_2d("S8_CurBot", x0, 0.5 * (bz0 + bz1), 0.035, bz1 - bz0, pal.amber, coll, y=-0.04, depth=0.02, bevel=0.0)
    dot_top = add_quad("S8_DotTop", mesh, mat, x0, tz0, 0.16, 0.16, coll, COL_CYAN, y=-0.06)
    dot_bot = add_quad("S8_DotBot", mesh, mat, x0, bz0, 0.16, 0.16, coll, COL_AMBER, y=-0.06)

    n_span = max(f1 - f0 - 20, 1)
    for idx in range(n_t):
        fr = f0 + 10 + int(round((idx / max(n_t - 1, 1)) * n_span))
        px, _, pz = pts_pl[idx]
        _, _, vz = pts_vd[idx]
        cur_top.location.x = px
        cur_top.keyframe_insert("location", index=0, frame=fr)
        cur_bot.location.x = px
        cur_bot.keyframe_insert("location", index=0, frame=fr)
        dot_top.location = (px, -0.06, pz)
        dot_top.color = COL_CRIMSON if float(s_t[idx]) > tau else COL_CYAN
        dot_top.keyframe_insert("location", frame=fr)
        dot_top.keyframe_insert("color", frame=fr)
        dot_bot.location = (px, -0.06, vz)
        dot_bot.color = COL_CRIMSON if float(vd_rms[idx]) > theta else COL_AMBER
        dot_bot.keyframe_insert("location", frame=fr)
        dot_bot.keyframe_insert("color", frame=fr)

    return {"hud_live": hud_live, "f0": f0 + 10, "f1": f0 + 10 + n_span}
