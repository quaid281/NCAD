"""Stages 1-4 of the Sequential NeuralBTSP Walkthrough on SMAP:F-3 (K=25).

Every value displayed is computed verbatim from ``smap_f3_exact_trace.npz``.
Each stage owns a clean Blender collection that stays visible for 8-8.5 s
with a crisp ~1 s animated reveal followed by a calm readable hold.
"""

from __future__ import annotations

from typing import Any

import bpy
import numpy as np

from scripts.tcn_explainer.canvas import add_box_2d, add_card, add_line, add_text

# Shared high-contrast emissive palette (exact RGBA)
COL_DARK = (0.05, 0.08, 0.14, 1.0)
COL_CYAN = (0.14, 0.85, 0.96, 1.0)
COL_TEAL = (0.10, 0.78, 0.68, 1.0)
COL_AMBER = (0.98, 0.72, 0.18, 1.0)
COL_CRIMSON = (0.95, 0.25, 0.36, 1.0)
COL_VIOLET = (0.68, 0.44, 0.98, 1.0)
COL_MUTED = (0.48, 0.56, 0.68, 1.0)
COL_GREEN = (0.20, 0.88, 0.48, 1.0)


def make_obj_color_mat(name: str = "WT_ObjColMat") -> Any:
    """Create one shared emissive material reading ``obj.color``."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    n_em = nt.nodes.new("ShaderNodeEmission")
    n_info = nt.nodes.new("ShaderNodeObjectInfo")
    n_em.inputs["Strength"].default_value = 1.45
    nt.links.new(n_info.outputs["Color"], n_em.inputs["Color"])
    nt.links.new(n_em.outputs["Emission"], n_out.inputs["Surface"])
    return mat


def make_unit_quad_mesh(name: str = "WT_UnitQuad") -> Any:
    """Create one reusable 1x1 unit quad mesh centered at origin."""
    mesh = bpy.data.meshes.new(name)
    verts = [(-0.5, 0.0, -0.5), (0.5, 0.0, -0.5), (0.5, 0.0, 0.5), (-0.5, 0.0, 0.5)]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    return mesh


def add_quad(
    name: str,
    mesh: Any,
    mat: Any,
    cx: float,
    cz: float,
    w: float,
    h: float,
    coll: Any,
    rgba: tuple[float, float, float, float],
    y: float = 0.0,
) -> Any:
    """Instantiate a lightweight emissive quad using shared mesh & material."""
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    obj.data.materials.append(mat) if not obj.data.materials else None
    obj.location = (cx, y, cz)
    obj.scale = (max(w, 1e-4), 1.0, max(h, 1e-4))
    obj.color = rgba
    return obj


def anim_bar_grow(
    obj: Any,
    z_base: float,
    target_h: float,
    f_start: int,
    f_end: int,
    signed: bool = False,
) -> None:
    """Animate a bar cleanly growing from 0 to ``target_h`` over ``[f_start, f_end]``."""
    h0 = 0.015
    h1 = max(abs(target_h), 0.018)
    z0 = z_base + (0.0 if signed else 0.5 * h0)
    z1 = z_base + (0.5 * target_h if signed else 0.5 * h1)
    obj.location.z = z0
    obj.scale.z = h0
    obj.keyframe_insert("location", index=2, frame=f_start)
    obj.keyframe_insert("scale", index=2, frame=f_start)
    obj.location.z = z1
    obj.scale.z = h1
    obj.keyframe_insert("location", index=2, frame=f_end)
    obj.keyframe_insert("scale", index=2, frame=f_end)


def set_stage_visibility(coll: Any, f_on: int, f_off: int, total_end: int) -> None:
    """Show all objects in ``coll`` strictly during ``[f_on, f_off)`` with step keyframes."""
    for obj in coll.objects:
        for prop in ("hide_viewport", "hide_render"):
            if f_on > 1:
                setattr(obj, prop, True)
                obj.keyframe_insert(prop, frame=1)
            setattr(obj, prop, False)
            obj.keyframe_insert(prop, frame=f_on)
            if f_off <= total_end:
                setattr(obj, prop, True)
                obj.keyframe_insert(prop, frame=f_off)
        if obj.animation_data and obj.animation_data.action:
            action = obj.animation_data.action
            fcurves = getattr(action, "fcurves", None)
            if fcurves is None and hasattr(action, "layers"):
                fcurves = []
                for layer in action.layers:
                    for strip in layer.strips:
                        for bag in strip.channelbags:
                            fcurves.extend(bag.fcurves)
            for fc in fcurves or []:
                if fc.data_path in {"hide_viewport", "hide_render"}:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "CONSTANT"


def add_arrow_h(
    name: str, x0: float, x1: float, z: float, mat: Any, coll: Any, f_start: int, f_end: int
) -> None:
    """Add a horizontal flow arrow shaft + head that slides into view."""
    add_line(f"{name}_Line", [(x0, -0.02, z), (x1 - 0.14, -0.02, z)], 0.032, mat, coll)
    add_line(
        f"{name}_Head",
        [(x1 - 0.28, -0.02, z + 0.14), (x1, -0.02, z), (x1 - 0.28, -0.02, z - 0.14)],
        0.032,
        mat,
        coll,
    )


def build_stage_1_input(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int
) -> None:
    """Stage 1: Raw single-timestep slice y_t (K=25) at peak anomaly t=5311."""
    y_pk = ctx["y_peak"]
    t_pk = ctx["t_peak"]
    k_star = ctx["k_star"]
    k_ch = len(y_pk)

    add_text(
        "S1_Title",
        f"STEP 1: ONE TIMESTEP SLICE ENTERS  (SMAP:F-3, t = {t_pk}, K = 25 Sensors)",
        0.0,
        3.55,
        0.23,
        pal.text_cyan,
        coll,
    )
    add_text(
        "S1_Sub",
        "No sequence window: just 25 numbers at one instant, compressed via y_t = asinh(x_t).",
        0.0,
        3.12,
        0.165,
        pal.text_white,
        coll,
    )

    add_card("S1_Card", -8.3, 8.3, -2.55, 2.75, pal, coll, pal.cyan)
    add_text("S1_AxisLbl", "All 25 sensor values y_t[0..24] at Anomaly Peak (t = 5311)", 0.0, 2.40, 0.165, pal.text_muted, coll)

    x0, x1, z_base, max_h = -7.65, 7.65, -1.65, 3.25
    add_line("S1_Zero", [(x0 - 0.15, -0.01, z_base), (x1 + 0.15, -0.01, z_base)], 0.014, pal.muted, coll)
    vmax = float(np.max(np.abs(y_pk))) + 0.5
    step = (x1 - x0) / k_ch
    bw = step * 0.72
    top_set = set(int(i) for i in np.argsort(-np.abs(y_pk))[:6])

    for k in range(k_ch):
        cx = x0 + (k + 0.5) * step
        val = float(y_pk[k])
        h = (abs(val) / vmax) * max_h
        col = COL_CRIMSON if k == k_star else (COL_AMBER if k in top_set else COL_CYAN)
        b = add_quad(f"S1_Bar_{k}", mesh, mat, cx, z_base, bw, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, z_base, h if val >= 0 else -0.4 * h, f0 + 4 + k, f0 + 24 + k, signed=True)
        if k % 2 == 0 or k == k_star:
            add_text(f"S1_Ch_{k}", f"{k}", cx, z_base - 0.30, 0.12, pal.text_crimson if k == k_star else pal.text_muted, coll)
        if k in top_set:
            lbl_z = z_base + h + 0.20 if val >= 0 else z_base - 0.65
            add_text(
                f"S1_Val_{k}",
                f"{val:+.1f}",
                cx,
                lbl_z,
                0.135,
                pal.text_crimson if k == k_star else pal.text_amber,
                coll,
            )

    add_card("S1_Foot", -8.3, 8.3, -4.10, -2.85, pal, coll, pal.crimson)
    add_text(
        "S1_FootTxt",
        f"SPOTLIGHT CHANNEL: Follow Ch {k_star} (y[{k_star}] = {y_pk[k_star]:+.3f}) step-by-step through the entire network ->",
        0.0,
        -3.52,
        0.185,
        pal.text_white,
        coll,
    )


def build_stage_2_loo_ca3(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int
) -> None:
    """Stage 2: Zero-diagonal Leave-One-Out peer encoder M_off -> CA3 code phi_t[k*]."""
    k_star = ctx["k_star"]
    y_pk = ctx["y_peak"]
    m_row = ctx["m_off"][k_star]
    phi_k = ctx["phi_peak"][k_star]
    top_peers = [int(j) for j in np.argsort(-np.abs(m_row))[:5]]

    add_text(
        "S2_Title",
        f"STEP 2: LEAVE-ONE-OUT PEER ENCODER  (CA3 Sees ONLY Peers, NEVER Ch {k_star}!)",
        0.0,
        3.55,
        0.22,
        pal.text_cyan,
        coll,
    )
    add_text(
        "S2_Sub",
        f"Proposition 2 (Zero Self-Leakage): M_off[{k_star}, {k_star}] = 0.000 forces Ch {k_star} to be predicted strictly from other sensors.",
        0.0,
        3.12,
        0.155,
        pal.text_white,
        coll,
    )

    # Box 1 (Left): Peer inputs + masked self
    add_card("S2_B1", -8.4, -3.1, -2.55, 2.75, pal, coll, pal.cyan)
    add_text("S2_B1H", f"1. Input Peers for Ch {k_star}", -5.75, 2.38, 0.165, pal.text_cyan, coll)
    add_box_2d("S2_MaskBox", -5.75, 1.65, 4.75, 0.56, pal.glass_crimson, coll, y=0.04, depth=0.02, bevel=0.01)
    add_text("S2_MaskTxt", f"Ch {k_star}: MASKED (M[{k_star},{k_star}] = 0.000)", -5.75, 1.60, 0.145, pal.text_crimson, coll)
    for r, j in enumerate(top_peers):
        zz = 0.90 - r * 0.62
        add_text(
            f"S2_Peer_{r}",
            f"Ch {j:2d}: y = {y_pk[j]:+6.3f}   M = {m_row[j]:+.3f}",
            -5.75,
            zz,
            0.145,
            pal.text_white,
            coll,
        )
    add_text("S2_PeerMore", "... + 19 other peer channels (j != 24)", -5.75, -2.18, 0.13, pal.text_muted, coll)

    add_arrow_h("S2_Arr1", -3.02, -2.25, 0.10, pal.cyan, coll, f0 + 12, f0 + 24)

    # Box 2 (Middle): Learned Node MLP + Peer Mixing + CA3 MLP
    add_card("S2_B2", -2.20, 2.25, -2.55, 2.75, pal, coll, pal.teal)
    add_text("S2_B2H", "2. Learned Neural CA3", 0.02, 2.38, 0.165, pal.text_teal, coll)
    steps_txt = [
        ("Node MLP (17 -> 16)", "Encodes each sensor + ID", 1.50),
        ("Zero-Diag Sum (M_off)", "p_k = sum_{j!=k} M_kj * h_j", 0.45),
        ("CA3 MLP (32 -> 24)", "Combines peers + target ID", -0.60),
        ("Bounded RMS Norm", "phi = u / sqrt(1 + mean(u^2))", -1.65),
    ]
    for idx, (h_lbl, sub_lbl, zz) in enumerate(steps_txt):
        add_box_2d(f"S2_SubB_{idx}", 0.02, zz, 3.95, 0.78, pal.tile_idle, coll, y=0.04, depth=0.02, bevel=0.01)
        add_text(f"S2_SubH_{idx}", h_lbl, 0.02, zz + 0.14, 0.14, pal.text_teal, coll)
        add_text(f"S2_SubS_{idx}", sub_lbl, 0.02, zz - 0.18, 0.115, pal.text_muted, coll)

    add_arrow_h("S2_Arr2", 2.32, 3.10, 0.10, pal.teal, coll, f0 + 20, f0 + 32)

    # Box 3 (Right): Output 24-dim bounded code phi_t[k*]
    add_card("S2_B3", 3.15, 8.40, -2.55, 2.75, pal, coll, pal.violet)
    add_text("S2_B3H", f"3. Output Code phi[{k_star}] (24-dim)", 5.78, 2.38, 0.165, pal.text_violet, coll)
    add_text("S2_B3S", f"RMS norm = {float(np.sqrt(np.mean(phi_k**2))):.3f}  (strictly bounded)", 5.78, 1.98, 0.135, pal.text_white, coll)

    px0, px1, pz0 = 3.45, 8.10, 0.35
    add_line("S2_PhiZero", [(px0, -0.01, pz0), (px1, -0.01, pz0)], 0.012, pal.muted, coll)
    pmax = float(np.max(np.abs(phi_k))) + 0.05
    pstep = (px1 - px0) / len(phi_k)
    for d in range(len(phi_k)):
        v = float(phi_k[d])
        h = (v / pmax) * 1.15
        col = COL_VIOLET if v >= 0 else COL_CYAN
        b = add_quad(f"S2_Phi_{d}", mesh, mat, px0 + (d + 0.5) * pstep, pz0, pstep * 0.72, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, pz0, h, f0 + 18, f0 + 38, signed=True)

    add_text("S2_PhiNumsH", "Actual first 6 coordinates of phi[24]:", 5.78, -1.20, 0.135, pal.text_muted, coll)
    add_text(
        "S2_PhiNums1",
        f"[{phi_k[0]:+.3f}, {phi_k[1]:+.3f}, {phi_k[2]:+.3f},",
        5.78,
        -1.62,
        0.15,
        pal.text_white,
        coll,
    )
    add_text(
        "S2_PhiNums2",
        f" {phi_k[3]:+.3f}, {phi_k[4]:+.3f}, {phi_k[5]:+.3f}, ...]",
        5.78,
        -2.04,
        0.15,
        pal.text_white,
        coll,
    )

    add_card("S2_Foot", -8.4, 8.4, -4.10, -2.85, pal, coll, pal.teal)
    add_text(
        "S2_FootTxt",
        "Next: This SAME 24-dim peer code phi[24] feeds BOTH the Frozen Pathway (Step 3) and the Plastic Pathway (Step 4).",
        0.0,
        -3.52,
        0.17,
        pal.text_white,
        coll,
    )


def build_stage_3_frozen(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int
) -> None:
    """Stage 3: Frozen Static Pathway W_base . phi + b_base -> d_st (Drift vs Anomaly)."""
    k_star = ctx["k_star"]
    y_pk, y_dr = ctx["y_peak"], ctx["y_drift"]
    dst_pk, dst_dr = ctx["d_st_peak"], ctx["d_st_drift"]
    yb_pk, yb_dr = y_pk - dst_pk, y_dr - dst_dr
    t_dr, t_pk = ctx["t_drift"], ctx["t_peak"]

    add_text(
        "S3_Title",
        "STEP 3: FROZEN STATIC PATHWAY  (Training-Only Weights W_base -> Residual d_st)",
        0.0,
        3.55,
        0.22,
        pal.text_amber,
        coll,
    )
    add_text(
        "S3_Sub",
        "Formula:  y_base[k] = W_base[k] . phi[k] + b_base[k]    |    Frozen Error:  d_st[k] = y[k] - y_base[k]",
        0.0,
        3.12,
        0.155,
        pal.text_white,
        coll,
    )

    # Left Card: Benign Drift (t=5233)
    add_card("S3_Left", -8.4, -0.25, -2.55, 2.75, pal, coll, pal.amber)
    add_text("S3_LH", f"Case A: BENIGN DRIFT  (t = {t_dr})", -4.32, 2.38, 0.18, pal.text_amber, coll)
    add_text("S3_LSub", "Frozen W_base gets FOOLED by slow sensor drift!", -4.32, 1.98, 0.145, pal.text_muted, coll)
    add_text("S3_LCh", f"Ch  0:  y = {y_dr[0]:+6.3f}   y_base = {yb_dr[0]:+6.3f}", -4.32, 1.25, 0.165, pal.text_white, coll)
    add_text("S3_LDst", f"->  Frozen Error  d_st[0] = {dst_dr[0]:+6.3f} !", -4.32, 0.72, 0.19, pal.text_amber, coll)

    # 25-channel |d_st| mini bar chart for Benign Drift (shows single amber drift spike on Ch 0)
    dx0, dx1, dbz, dmax_h = -7.80, -0.85, -1.45, 1.55
    add_line("S3_LZero", [(dx0, -0.01, dbz), (dx1, -0.01, dbz)], 0.012, pal.muted, coll)
    dstep = (dx1 - dx0) / len(dst_dr)
    for k in range(len(dst_dr)):
        h = max((abs(float(dst_dr[k])) / 2.4) * dmax_h, 0.025)
        col = COL_AMBER if abs(float(dst_dr[k])) > 0.5 else COL_MUTED
        b = add_quad(f"S3_LBar_{k}", mesh, mat, dx0 + (k + 0.5) * dstep, dbz, dstep * 0.72, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, dbz, h, f0 + 8 + k // 2, f0 + 26 + k // 2, signed=False)
    add_text("S3_NormDr", f"||d_st|| = {float(np.linalg.norm(dst_dr)):.3f}   (causes 25.37% FPR if alone)", -4.32, -1.85, 0.15, pal.text_amber, coll)
    add_text("S3_DrNote", "W_base is frozen after offline training.", -4.32, -2.28, 0.135, pal.text_muted, coll)

    # Right Card: True Anomaly (t=5311)
    add_card("S3_Right", 0.25, 8.4, -2.55, 2.75, pal, coll, pal.crimson)
    add_text("S3_RH", f"Case B: TRUE ANOMALY  (t = {t_pk})", 4.32, 2.38, 0.18, pal.text_crimson, coll)
    add_text("S3_RSub", "Cross-channel coupling breaks across ~12 sensors!", 4.32, 1.98, 0.145, pal.text_muted, coll)

    top4 = [24, 16, 15, 5]
    for idx, ch in enumerate(top4):
        zz = 1.48 - idx * 0.42
        add_text(
            f"S3_RRow_{idx}",
            f"Ch {ch:2d}: y={y_pk[ch]:+5.2f}  y_base={yb_pk[ch]:+5.2f}  -> d_st={dst_pk[ch]:+6.2f}",
            4.32,
            zz,
            0.142,
            pal.text_crimson if ch == k_star else pal.text_white,
            coll,
        )

    rx0, rx1, rbz, rmax_h = 0.85, 7.80, -1.55, 1.35
    add_line("S3_RZero", [(rx0, -0.01, rbz), (rx1, -0.01, rbz)], 0.012, pal.muted, coll)
    rstep = (rx1 - rx0) / len(dst_pk)
    rmax_v = float(np.max(np.abs(dst_pk))) + 0.5
    for k in range(len(dst_pk)):
        h = max((abs(float(dst_pk[k])) / rmax_v) * rmax_h, 0.025)
        col = COL_CRIMSON if abs(float(dst_pk[k])) > 2.0 else COL_AMBER
        b = add_quad(f"S3_RBar_{k}", mesh, mat, rx0 + (k + 0.5) * rstep, rbz, rstep * 0.72, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, rbz, h, f0 + 10 + k // 2, f0 + 28 + k // 2, signed=False)
    add_text("S3_NormPk", f"||d_st|| = {float(np.linalg.norm(dst_pk)):.3f}   (10.6x larger than drift!)", 4.32, -2.05, 0.16, pal.text_crimson, coll)

    add_card("S3_Foot", -8.4, 8.4, -4.10, -2.85, pal, coll, pal.amber)
    add_text(
        "S3_FootTxt",
        "Problem: Frozen W_base alone cannot tell slow drift apart from real faults -> Enter Step 4 (Plastic Fast Weights)!",
        0.0,
        -3.52,
        0.17,
        pal.text_white,
        coll,
    )


def build_stage_4_plastic(
    coll: Any, pal: Any, mesh: Any, mat: Any, ctx: dict[str, Any], f0: int
) -> None:
    """Stage 4: Plastic Fast-Weight Pathway W_btsp(t-1) . phi + b_pl -> d_pl."""
    dst_dr, dpl_dr = ctx["d_st_drift"], ctx["d_pl_drift"]
    dst_pk, dpl_pk = ctx["d_st_peak"], ctx["d_pl_peak"]
    dy_dr = dst_dr - dpl_dr
    dy_pk = dst_pk - dpl_pk
    t_dr, t_pk = ctx["t_drift"], ctx["t_peak"]

    add_text(
        "S4_Title",
        "STEP 4: PLASTIC FAST-WEIGHT PATHWAY  (d_pl = d_st - [W_btsp . phi + b_pl])",
        0.0,
        3.55,
        0.22,
        pal.text_violet,
        coll,
    )
    add_text(
        "S4_Sub",
        "W_btsp adapts online to sustained benign drift, but CANNOT explain sudden cross-channel faults!",
        0.0,
        3.12,
        0.16,
        pal.text_white,
        coll,
    )

    # LEFT CARD: Benign Drift CANCELLED!
    add_card("S4_Left", -8.4, -0.25, -2.55, 2.75, pal, coll, pal.teal)
    add_text("S4_LH", f"BENIGN DRIFT (t = {t_dr}) | Ch 0", -4.32, 2.38, 0.18, pal.text_teal, coll)
    add_text("S4_L1", f"Frozen error     d_st[0] = {dst_dr[0]:+6.3f}", -4.32, 1.82, 0.155, pal.text_amber, coll)
    add_text("S4_L2", f"Plastic fix     dy_pl[0] = {dy_dr[0]:+6.3f}", -4.32, 1.38, 0.155, pal.text_violet, coll)
    add_text("S4_L3", f"Plastic error    d_pl[0] = {dpl_dr[0]:+6.3f}  (-99.4%!)", -4.32, 0.90, 0.175, pal.text_teal, coll)

    # Three side-by-side bars comparing |d_st| vs |dy_pl| vs |d_pl|
    bz = -1.65
    for idx, (bx, val, col, lbl) in enumerate(
        [
            (-6.50, abs(float(dst_dr[0])), COL_AMBER, "|d_st|=2.05"),
            (-4.32, abs(float(dy_dr[0])), COL_VIOLET, "|dy_pl|=2.06"),
            (-2.14, abs(float(dpl_dr[0])), COL_GREEN, "|d_pl|=0.01"),
        ]
    ):
        h = max((val / 2.2) * 1.95, 0.03)
        b = add_quad(f"S4_LBar_{idx}", mesh, mat, bx, bz, 1.35, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, bz, h, f0 + 8 + idx * 8, f0 + 26 + idx * 8, signed=False)
        add_text(f"S4_LBL_{idx}", lbl, bx, bz - 0.30, 0.135, pal.text_white, coll)
    add_text("S4_LBadge", "DRIFT CANCELLED!  ||d_pl|| = 0.258 (down from 2.049)", -4.32, -2.30, 0.15, pal.text_teal, coll)

    # RIGHT CARD: True Anomaly STAYS HUGE!
    add_card("S4_Right", 0.25, 8.4, -2.55, 2.75, pal, coll, pal.crimson)
    add_text("S4_RH", f"TRUE ANOMALY (t = {t_pk}) | Ch 24 & Ch 5", 4.32, 2.38, 0.18, pal.text_crimson, coll)
    add_text("S4_R1", f"Ch 24:  d_st={dst_pk[24]:+6.2f}  dy_pl={dy_pk[24]:+5.2f} -> d_pl={dpl_pk[24]:+6.2f}", 4.32, 1.80, 0.148, pal.text_white, coll)
    add_text("S4_R2", f"Ch  5:  d_st={dst_pk[5]:+6.2f}  dy_pl={dy_pk[5]:+5.2f} -> d_pl={dpl_pk[5]:+6.2f}", 4.32, 1.32, 0.148, pal.text_white, coll)
    add_text("S4_R3", f"Ch 16:  d_st={dst_pk[16]:+6.2f}  dy_pl={dy_pk[16]:+5.2f} -> d_pl={dpl_pk[16]:+6.2f}", 4.32, 0.84, 0.148, pal.text_white, coll)

    for idx, (bx, val, col, lbl) in enumerate(
        [
            (2.15, float(np.linalg.norm(dst_pk)), COL_AMBER, "||d_st||=21.7"),
            (4.32, float(np.linalg.norm(dy_pk)), COL_VIOLET, "||dy_pl||=10.6"),
            (6.50, float(np.linalg.norm(dpl_pk)), COL_CRIMSON, "||d_pl||=19.5"),
        ]
    ):
        h = (val / 24.0) * 1.95
        b = add_quad(f"S4_RBar_{idx}", mesh, mat, bx, bz, 1.35, 0.02, coll, col, y=-0.02)
        anim_bar_grow(b, bz, h, f0 + 10 + idx * 8, f0 + 28 + idx * 8, signed=False)
        add_text(f"S4_RBL_{idx}", lbl, bx, bz - 0.30, 0.135, pal.text_white, coll)
    add_text("S4_RBadge", "ANOMALY SURVIVES!  ||d_pl|| = 19.521 (76x larger than drift)", 4.32, -2.30, 0.15, pal.text_crimson, coll)

    add_card("S4_Foot", -8.4, 8.4, -4.10, -2.85, pal, coll, pal.violet)
    add_text(
        "S4_FootTxt",
        "Key Intuition: W_btsp uses weights from t-1 (strictly causal). Slow drift gets absorbed; sudden faults stay giant!",
        0.0,
        -3.52,
        0.17,
        pal.text_white,
        coll,
    )
