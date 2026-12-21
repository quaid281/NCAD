"""Modular Blender 5.3 builder for the exact-value SMAP:F-3 (K=25) NeuralBTSP trace."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import bpy
import numpy as np

from scripts.tcn_explainer.canvas import (
    COL_AMBER,
    COL_BG,
    COL_CRIMSON,
    COL_CYAN,
    COL_MUTED,
    COL_TEAL,
    COL_VIOLET,
    OrthoPalette,
    add_box_2d,
    add_card,
    add_line,
    add_text,
    clear_scene,
    configure_mp4_output,
    ensure_collection,
    setup_ortho_scene,
)


def _make_obj_color_emissive_mat(name: str, strength: float = 2.0) -> bpy.types.Material:
    """Single compiled shader reading per-object ``obj.color`` for 600+ fast heatmap tiles."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (-360, 120)
    nt.links.new(obj_info.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(obj_info.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = strength
    bsdf.inputs["Roughness"].default_value = 0.30
    return mat


def _diverging_rgba(val: float, vmax: float) -> tuple[float, float, float, float]:
    """Map signed real values in [-vmax, +vmax] to grayscale-safe Cyan -> Dark -> Crimson."""
    x = float(np.clip(val / max(vmax, 1e-6), -1.0, 1.0))
    mag = abs(x) ** 0.72
    base = np.array([0.045, 0.068, 0.125], dtype=np.float64)
    if x >= 0.0:
        hi = np.array([0.96, 0.28, 0.42], dtype=np.float64)
    else:
        hi = np.array([0.14, 0.84, 0.94], dtype=np.float64)
    rgb = base * (1.0 - mag) + hi * mag
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)


def _add_fast_tile(
    name: str,
    mesh: bpy.types.Mesh,
    mat: bpy.types.Material,
    x: float,
    z: float,
    w: float,
    h: float,
    coll: bpy.types.Collection,
    color: tuple[float, float, float, float],
    y: float = 0.02,
) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (x, y, z)
    obj.scale = (w, 0.03, h)
    obj.color = color
    if not obj.data.materials:
        obj.data.materials.append(mat)
    coll.objects.link(obj)
    return obj


def _shared_unit_cube_mesh(name: str, mat: bpy.types.Material) -> bpy.types.Mesh:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    tmp = bpy.context.active_object
    mesh = tmp.data.copy()
    mesh.name = name
    mesh.materials.append(mat)
    bpy.data.objects.remove(tmp, do_unlink=True)
    return mesh


def _build_bar_row(
    prefix: str,
    n_bars: int,
    x0: float,
    x1: float,
    z_base: float,
    max_h: float,
    mesh: bpy.types.Mesh,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    color: tuple[float, float, float, float],
    signed: bool = False,
) -> list[bpy.types.Object]:
    step = (x1 - x0) / float(n_bars)
    bar_w = step * 0.72
    objs: list[bpy.types.Object] = []
    for k in range(n_bars):
        cx = x0 + (k + 0.5) * step
        o = _add_fast_tile(f"{prefix}_{k:02d}", mesh, mat, cx, z_base, bar_w, 0.03, coll, color, y=0.0)
        objs.append(o)
    add_line(
        f"{prefix}_ZeroAxis",
        [(x0 - 0.04, -0.02, z_base), (x1 + 0.04, -0.02, z_base)],
        0.008,
        OrthoPalette.emissive(f"{prefix}_AxMat", (0.28, 0.42, 0.62, 1.0), 0.9),
        coll,
    )
    return objs


def _keyframe_bar_series(
    objs: list[bpy.types.Object],
    values: np.ndarray,
    z_base: float,
    max_h: float,
    vmax: float,
    frames: np.ndarray,
    signed: bool = False,
    pos_col: tuple[float, float, float, float] = COL_CYAN,
    neg_col: tuple[float, float, float, float] = COL_AMBER,
    alert_col: Optional[tuple[float, float, float, float]] = None,
    alert_thr: float = 1e9,
) -> None:
    """Keyframe exact bar heights (and sign colors) across all trace frames."""
    n_t, n_ch = values.shape
    for ti in range(n_t):
        fr = int(frames[ti])
        row = values[ti]
        for k in range(n_ch):
            v = float(row[k])
            if signed:
                norm = float(np.clip(v / max(vmax, 1e-6), -1.0, 1.0))
                h = max(0.02, abs(norm) * max_h)
                zc = z_base + (0.5 * h if norm >= 0.0 else -0.5 * h)
                col = alert_col if (alert_col is not None and abs(v) >= alert_thr) else (pos_col if norm >= 0.0 else neg_col)
            else:
                norm = float(np.clip(abs(v) / max(vmax, 1e-6), 0.0, 1.0))
                h = max(0.02, norm * max_h)
                zc = z_base + 0.5 * h
                col = alert_col if (alert_col is not None and abs(v) >= alert_thr) else pos_col
            obj = objs[k]
            obj.location.z = zc
            obj.scale.z = h
            obj.color = col
            obj.keyframe_insert(data_path="location", index=2, frame=fr)
            obj.keyframe_insert(data_path="scale", index=2, frame=fr)
            obj.keyframe_insert(data_path="color", frame=fr)


def _install_hud_handler(
    trace_dict: dict[str, Any],
    frames: np.ndarray,
    hud_names: dict[str, str],
) -> None:
    """Register a lightweight frame-change callback updating exact numeric HUD text."""
    # Store compact arrays on bpy.app.driver_namespace so it persists during render
    ns = bpy.app.driver_namespace
    ns["NBTSP_TRACE"] = {
        "frames": frames.tolist(),
        "t_idx": trace_dict["t_indices"].tolist(),
        "gamma": trace_dict["gamma_t"].tolist(),
        "vd_rms": trace_dict["vd_rms"].tolist(),
        "g_plat": trace_dict["g_plat"].tolist(),
        "max_w": trace_dict["max_abs_w"].tolist(),
        "s_t": trace_dict["s_t"].tolist(),
        "s_nopl": trace_dict["s_nopl"].tolist(),
        "y_true": trace_dict["y_true"].tolist(),
        "theta": float(trace_dict["theta_plat"]),
        "tau": float(trace_dict["tau_995"]),
        "eta": float(trace_dict["eta"]),
        "hud_names": hud_names,
    }

    def _update_hud(scene: bpy.types.Scene) -> None:
        st = bpy.app.driver_namespace.get("NBTSP_TRACE")
        if not st:
            return
        fr = scene.frame_current
        fr_arr = st["frames"]
        idx = int(np.searchsorted(fr_arr, fr, side="right")) - 1
        idx = max(0, min(len(fr_arr) - 1, idx))

        t_val = st["t_idx"][idx]
        gam = st["gamma"][idx]
        vd = st["vd_rms"][idx]
        gp = st["g_plat"][idx]
        mw = st["max_w"][idx]
        sc = st["s_t"][idx]
        sn = st["s_nopl"][idx]
        yt = st["y_true"][idx]
        th = st["theta"]
        tau = st["tau"]

        if yt > 0:
            phase = f"ANOMALY ACTIVE  |  t = {t_val}  |  Cross-channel residual spikes s_t > tau_99.5"
        elif idx < 75:
            phase = f"PRE-ANOMALY DRIFT  |  t = {t_val}  |  W_btsp suppresses benign drift (FPR 0.84% vs 25.37% frozen)"
        else:
            phase = f"POST-ANOMALY RECOVERY  |  t = {t_val}  |  Residual settles & V_d drops below theta_plat"

        alert_str = "ALERT: s_t > tau!" if sc > tau else "NOMINAL (s_t <= tau)"
        metrics_line = (
            f"t={t_val}   |   gamma={gam:.3f}   |   V_d_rms={vd:.3f} (theta={th:.3f})   |   "
            f"g_plat={gp:.3f}   |   max|W|={mw:.2f} / 2.50   |   s_t={sc:.2f} (tau={tau:.2f})   |   NoPlast={sn:.2f}"
        )

        hn = st["hud_names"]
        for key, body in (
            ("phase", phase),
            ("metrics", metrics_line),
            ("alert", alert_str),
            ("gamma_lbl", f"Soma gamma_t = {gam:.3f}"),
            ("vd_lbl", f"V_d_rms={vd:.3f} | g_plat={gp:.3f}"),
            ("score_lbl", f"s_t = {sc:.2f}  (tau = {tau:.2f})"),
        ):
            obj = bpy.data.objects.get(hn[key])
            if obj is not None and obj.type == "FONT":
                obj.data.body = body

    bpy.app.handlers.frame_change_pre[:] = [
        h for h in bpy.app.handlers.frame_change_pre if getattr(h, "__name__", "") != "_update_hud"
    ]
    bpy.app.handlers.frame_change_pre.append(_update_hud)
    _update_hud(bpy.context.scene)


def build_smap25_blender_scene(
    trace_npz: Path,
    save_blend_path: Optional[Path] = None,
    mp4_path: Optional[Path] = None,
    render_anim: bool = False,
    preview_frames: Optional[list[tuple[int, Path]]] = None,
    frames_per_step: int = 2,
) -> dict[str, Any]:
    """Build the 100% real-value 2.5D orthographic SMAP:F-3 (K=25) animation in Blender 5.3."""
    z = np.load(trace_npz)
    trace = {k: z[k] for k in z.files}
    n_t, k_ch = trace["y_t"].shape
    d_ca3 = trace["w_btsp"].shape[2]
    frames = np.arange(1, n_t * frames_per_step + 1, frames_per_step, dtype=np.int32)
    frame_end = int(frames[-1]) + frames_per_step

    clear_scene()
    setup_ortho_scene(fps=30, frame_end=frame_end)
    bpy.context.scene.eevee.taa_render_samples = 16

    pal = OrthoPalette()
    bg_coll = ensure_collection("01_Backdrop_Header")
    p1_coll = ensure_collection("02_Input_And_LOO_Mask")
    p2_coll = ensure_collection("03_Dual_CA1_And_Soma")
    p3_coll = ensure_collection("04_Apical_Gate_And_Wbtsp")
    p4_coll = ensure_collection("05_Causal_Score")

    tile_mat = _make_obj_color_emissive_mat("Mat_ObjColorTile", strength=1.85)
    tile_mesh = _shared_unit_cube_mesh("UnitTileMesh", tile_mat)

    # Backdrop & Header
    add_box_2d("Backdrop", 0.0, 0.0, 19.2, 11.2, pal.bg_plane, bg_coll, y=0.36, depth=0.04, bevel=0.0)
    add_text(
        "MainTitle",
        "NeuralBTSP Exact Quantitative Trace: SMAP:F-3 (K = 25 Channels, Live PyTorch/Numba Tensors)",
        0.0, 4.55, 0.255, pal.text_white, bg_coll,
    )
    phase_obj = add_text("HUD_Phase", "PRE-ANOMALY DRIFT", 0.0, 4.14, 0.175, pal.text_cyan, bg_coll)

    # =====================================================================
    # CARD 1 (TOP-LEFT): 25 INPUT CHANNELS y_t + 25x25 ZERO-DIAG M_off
    # =====================================================================
    add_card("Card_Stage1", -8.55, -3.05, 0.15, 3.82, pal, p1_coll, pal.border)
    add_text("C1_Hdr", "1. Input y_t (25,) & Zero-Diag M_off (25x25)", -5.80, 3.56, 0.155, pal.text_cyan, p1_coll)
    add_text("C1_SubY", "asinh(x_t) across 25 sensors", -7.05, 3.22, 0.115, pal.text_muted, p1_coll)
    add_text("C1_SubM", "Learned M_off (M_kk = 0 red)", -4.35, 3.22, 0.115, pal.text_muted, p1_coll)

    y_bars = _build_bar_row("Bar_Y", k_ch, -8.35, -5.70, 1.55, 1.35, tile_mesh, tile_mat, p1_coll, COL_CYAN, signed=True)
    y_vmax = float(np.percentile(np.abs(trace["y_t"]), 99.0)) + 0.5
    _keyframe_bar_series(y_bars, trace["y_t"], 1.55, 1.35, y_vmax, frames, signed=True, pos_col=COL_CYAN, neg_col=COL_AMBER)

    # Static 25x25 learned zero-diagonal peer mixing matrix M_off
    m_off = trace["m_off"]
    m_vmax = float(np.max(np.abs(m_off))) + 1e-6
    mx0, mz0, m_span = -5.45, 0.42, 2.22
    m_cell = m_span / float(k_ch)
    for r in range(k_ch):
        for c in range(k_ch):
            cx = mx0 + (c + 0.5) * m_cell
            cz = mz0 + (k_ch - 1 - r + 0.5) * m_cell
            col = (0.98, 0.22, 0.34, 1.0) if r == c else _diverging_rgba(float(m_off[r, c]), m_vmax)
            _add_fast_tile(f"Moff_{r:02d}_{c:02d}", tile_mesh, tile_mat, cx, cz, m_cell * 0.86, m_cell * 0.86, p1_coll, col, y=0.01)

    # =====================================================================
    # CARD 2 (TOP-CENTER): DUAL-POPULATION CA1 (d_st vs d_pl) & SOMA d_eff
    # =====================================================================
    add_card("Card_Stage2", -2.80, 3.05, 0.15, 3.82, pal, p2_coll, pal.teal)
    add_text("C2_Hdr", "2. Dual CA1 Residuals (25,) & Soma Competition", 0.12, 3.56, 0.155, pal.text_teal, p2_coll)
    add_text("C2_StLbl", "|d_st| Frozen W_base", -1.35, 3.22, 0.115, pal.text_muted, p2_coll)
    add_text("C2_PlLbl", "|d_pl| Plastic W_btsp", 1.60, 3.22, 0.115, pal.text_violet, p2_coll)
    gamma_obj = add_text("HUD_Gamma", "Soma gamma_t = 1.000", 0.12, 1.72, 0.13, pal.text_teal, p2_coll)
    add_text("C2_EffLbl", "|d_eff| = (1-gamma)|d_st| + gamma|d_pl| -> Scored Path", 0.12, 0.34, 0.115, pal.text_teal, p2_coll)

    d_vmax = float(np.percentile(np.abs(trace["d_st"]), 99.0)) + 0.5
    dst_bars = _build_bar_row("Bar_Dst", k_ch, -2.62, -0.05, 1.98, 1.05, tile_mesh, tile_mat, p2_coll, COL_MUTED)
    dpl_bars = _build_bar_row("Bar_Dpl", k_ch, 0.30, 2.87, 1.98, 1.05, tile_mesh, tile_mat, p2_coll, COL_VIOLET)
    deff_bars = _build_bar_row("Bar_Deff", k_ch, -2.40, 2.65, 0.56, 0.96, tile_mesh, tile_mat, p2_coll, COL_TEAL)

    _keyframe_bar_series(dst_bars, np.abs(trace["d_st"]), 1.98, 1.05, d_vmax, frames, signed=False, pos_col=COL_MUTED, alert_col=COL_AMBER, alert_thr=1.5)
    _keyframe_bar_series(dpl_bars, np.abs(trace["d_pl"]), 1.98, 1.05, d_vmax, frames, signed=False, pos_col=COL_VIOLET, alert_col=COL_CRIMSON, alert_thr=1.5)
    _keyframe_bar_series(deff_bars, np.abs(trace["d_eff"]), 0.56, 0.96, d_vmax, frames, signed=False, pos_col=COL_TEAL, alert_col=COL_CRIMSON, alert_thr=1.5)

    # =====================================================================
    # CARD 3 (TOP-RIGHT): CAUSAL SOMATIC SCORE s_t vs tau_99.5
    # =====================================================================
    add_card("Card_Stage4", 3.30, 8.55, 0.15, 3.82, pal, p4_coll, pal.crimson)
    add_text("C4_Hdr", "4. Causal Score s_t vs. tau_99.5", 5.92, 3.56, 0.155, pal.text_crimson, p4_coll)
    score_lbl = add_text("HUD_Score", "s_t = 0.00 (tau = 7.31)", 5.92, 3.24, 0.125, pal.text_white, p4_coll)
    add_text("C4_Legend", "Cyan = NeuralBTSP  |  Gray = NoPlast  |  Red = Anomaly", 5.92, 2.98, 0.10, pal.text_muted, p4_coll)
    alert_obj = add_text("HUD_Alert", "NOMINAL", 5.92, 0.42, 0.145, pal.text_crimson, p4_coll)

    sx0, sx1, sz0, sz1 = 3.58, 8.32, 0.72, 2.82
    s_max = max(float(np.max(trace["s_t"])), float(trace["tau_995"]) * 1.4) * 1.06
    tau_z = sz0 + (float(trace["tau_995"]) / s_max) * (sz1 - sz0)

    # Ground-truth anomaly shaded band
    a_idx = np.where(trace["y_true"] > 0)[0]
    if len(a_idx) > 0:
        ax0 = sx0 + (float(a_idx[0]) / max(n_t - 1, 1)) * (sx1 - sx0)
        ax1 = sx0 + (float(a_idx[-1]) / max(n_t - 1, 1)) * (sx1 - sx0)
        add_box_2d("AnomBand", 0.5 * (ax0 + ax1), 0.5 * (sz0 + sz1), ax1 - ax0, sz1 - sz0, pal.glass_crimson, p4_coll, y=0.06, depth=0.02, bevel=0.0)

    # Fixed threshold dashed-style line & full score trajectories (s_nopl muted + s_t bright cyan)
    add_line("Score_TauLine", [(sx0, -0.02, tau_z), (sx1, -0.02, tau_z)], 0.016, pal.crimson, p4_coll)
    pts_nopl = [
        (sx0 + (i / max(n_t - 1, 1)) * (sx1 - sx0), 0.02, sz0 + (min(float(trace["s_nopl"][i]), s_max) / s_max) * (sz1 - sz0))
        for i in range(n_t)
    ]
    pts_st = [
        (sx0 + (i / max(n_t - 1, 1)) * (sx1 - sx0), -0.01, sz0 + (min(float(trace["s_t"][i]), s_max) / s_max) * (sz1 - sz0))
        for i in range(n_t)
    ]
    add_line("Curve_Snopl", pts_nopl, 0.010, pal.muted, p4_coll)
    add_line("Curve_St", pts_st, 0.018, pal.cyan, p4_coll)

    # Moving vertical cursor + live glowing dot on s_t
    cursor = add_box_2d("Score_Cursor", sx0, 0.5 * (sz0 + sz1), 0.025, sz1 - sz0, pal.amber, p4_coll, y=-0.03, depth=0.02, bevel=0.0)
    dot = _add_fast_tile("Score_Dot", tile_mesh, tile_mat, sx0, sz0, 0.12, 0.12, p4_coll, COL_CYAN, y=-0.05)
    for ti in range(n_t):
        fr = int(frames[ti])
        px, _, pz = pts_st[ti]
        cursor.location.x = px
        cursor.keyframe_insert(data_path="location", index=0, frame=fr)
        dot.location = (px, -0.05, pz)
        dot.color = COL_CRIMSON if float(trace["s_t"][ti]) > float(trace["tau_995"]) else COL_CYAN
        dot.keyframe_insert(data_path="location", frame=fr)
        dot.keyframe_insert(data_path="color", frame=fr)

    # =====================================================================
    # CARD 4 (BOTTOM-LEFT): APICAL GATE (V_d_rms vs theta_plat, g_plat, max|W|)
    # =====================================================================
    add_card("Card_Apical", -8.55, -3.05, -3.95, -0.12, pal, p3_coll, pal.amber)
    add_text("C3a_Hdr", "3a. Internal Apical Gate (Not Scored)", -5.80, -0.40, 0.155, pal.text_amber, p3_coll)
    vd_lbl = add_text("HUD_Vd", "V_d_rms=0.00 | g_plat=0.00", -5.80, -0.74, 0.125, pal.text_white, p3_coll)

    # Three crisp vertical meters: V_d_rms (with static theta_plat line), g_plat, max|W| (with 2.50 cap)
    gz0, g_h = -3.45, 2.35
    meter_specs = [
        ("Meter_Vd", -7.45, trace["vd_rms"], 1.10, COL_AMBER, "V_d_rms"),
        ("Meter_Gplat", -5.80, trace["g_plat"], 1.00, COL_VIOLET, "g_plat"),
        ("Meter_MaxW", -4.15, trace["max_abs_w"], 2.50, COL_TEAL, "max|W|/2.5"),
    ]
    for m_name, mx, arr, vmax, col, lbl in meter_specs:
        add_box_2d(f"{m_name}_BG", mx, gz0 + 0.5 * g_h, 0.66, g_h, pal.tile_idle, p3_coll, y=0.06, depth=0.02, bevel=0.01)
        m_bar = _add_fast_tile(m_name, tile_mesh, tile_mat, mx, gz0, 0.56, 0.04, p3_coll, col, y=0.0)
        add_text(f"{m_name}_Txt", lbl, mx, -3.72, 0.125, pal.text_muted, p3_coll)
        for ti in range(n_t):
            fr = int(frames[ti])
            frac = float(np.clip(float(arr[ti]) / vmax, 0.01, 1.0))
            bh = frac * g_h
            m_bar.location.z = gz0 + 0.5 * bh
            m_bar.scale.z = bh
            if m_name == "Meter_Vd":
                m_bar.color = COL_CRIMSON if float(arr[ti]) > float(trace["theta_plat"]) else COL_AMBER
            else:
                m_bar.color = col
            m_bar.keyframe_insert(data_path="location", index=2, frame=fr)
            m_bar.keyframe_insert(data_path="scale", index=2, frame=fr)
            m_bar.keyframe_insert(data_path="color", frame=fr)

    # Static red theta_plat line across V_d_rms meter and W_max=2.50 ceiling line across max|W|
    th_z = gz0 + (float(trace["theta_plat"]) / 1.10) * g_h
    add_line("Line_ThetaPlat", [(-7.95, -0.03, th_z), (-6.95, -0.03, th_z)], 0.016, pal.crimson, p3_coll)
    add_text("Txt_Theta", f"theta={float(trace['theta_plat']):.2f}", -7.45, th_z + 0.15, 0.105, pal.text_crimson, p3_coll)
    wmax_z = gz0 + g_h
    add_line("Line_Wmax", [(-4.65, -0.03, wmax_z), (-3.65, -0.03, wmax_z)], 0.016, pal.crimson, p3_coll)
    add_text("Txt_Wmax", "W_max=2.5", -4.15, wmax_z + 0.14, 0.105, pal.text_crimson, p3_coll)

    # =====================================================================
    # CARD 5 (BOTTOM-RIGHT WIDE): LIVE 25x24 W_btsp(t) HEATMAP (600 TILES)
    # =====================================================================
    add_card("Card_Wbtsp", -2.80, 8.55, -3.95, -0.12, pal, p3_coll, pal.violet)
    add_text(
        "C3b_Hdr",
        "3b. Live Plastic Fast-Weight Matrix W_btsp(t)  [25 channels x 24 CA3 features, bounded in [-2.5, +2.5]]",
        2.88, -0.40, 0.152, pal.text_violet, p3_coll,
    )
    add_text("C3b_Legend", "Cyan = negative weight   |   Dark = 0.0   |   Crimson = positive weight   (Updates via z^-1 after score)", 2.88, -3.72, 0.115, pal.text_muted, p3_coll)

    wx0, wx1 = -2.42, 8.20
    wz0, wz1 = -3.48, -0.66
    w_cw = (wx1 - wx0) / float(d_ca3)
    w_ch = (wz1 - wz0) / float(k_ch)
    w_tiles: list[list[bpy.types.Object]] = []
    w_arr = trace["w_btsp"]  # (n_t, 25, 24)
    w_disp_max = max(float(np.percentile(np.abs(w_arr), 99.5)), 0.65)
    for r in range(k_ch):
        row_objs: list[bpy.types.Object] = []
        cz = wz0 + (k_ch - 1 - r + 0.5) * w_ch
        for c in range(d_ca3):
            cx = wx0 + (c + 0.5) * w_cw
            col0 = _diverging_rgba(float(w_arr[0, r, c]), w_disp_max)
            t_obj = _add_fast_tile(f"W_{r:02d}_{c:02d}", tile_mesh, tile_mat, cx, cz, w_cw * 0.88, w_ch * 0.82, p3_coll, col0, y=0.01)
            row_objs.append(t_obj)
        w_tiles.append(row_objs)

    # Keyframe every 2nd trace step (91 keys x 600 tiles) for smooth, snappy animation build
    for ti in range(0, n_t, 2):
        fr = int(frames[ti])
        mat_t = w_arr[ti]
        for r in range(k_ch):
            row_objs = w_tiles[r]
            for c in range(d_ca3):
                o = row_objs[c]
                o.color = _diverging_rgba(float(mat_t[r, c]), w_disp_max)
                o.keyframe_insert(data_path="color", frame=fr)

    # Bottom numeric telemetry readout bar
    add_card("Card_Footer", -8.55, 8.55, -4.78, -4.14, pal, bg_coll, pal.border)
    metrics_obj = add_text("HUD_Metrics", "t=0", 0.0, -4.46, 0.138, pal.text_white, bg_coll)

    hud_names = {
        "phase": phase_obj.name,
        "metrics": metrics_obj.name,
        "alert": alert_obj.name,
        "gamma_lbl": gamma_obj.name,
        "vd_lbl": vd_lbl.name,
        "score_lbl": score_lbl.name,
    }
    _install_hud_handler(trace, frames, hud_names)

    if save_blend_path is not None:
        save_blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_path))

    if preview_frames:
        scene = bpy.context.scene
        scene.render.image_settings.media_type = "IMAGE"
        scene.render.image_settings.file_format = "PNG"
        for fr_idx, png_path in preview_frames:
            png_path.parent.mkdir(parents=True, exist_ok=True)
            scene.frame_set(fr_idx)
            scene.render.filepath = str(png_path)
            bpy.ops.render.render(write_still=True)

    if render_anim and mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        configure_mp4_output(str(mp4_path))
        bpy.ops.render.render(animation=True)

    return {
        "objects": len(bpy.data.objects),
        "frame_end": frame_end,
        "n_steps": n_t,
        "blend": str(save_blend_path) if save_blend_path else None,
        "mp4": str(mp4_path) if mp4_path else None,
    }
