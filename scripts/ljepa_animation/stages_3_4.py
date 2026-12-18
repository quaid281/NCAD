"""Stages 3 & 4: 128-Monitor Expansion, Clamped Memory, Peer Subtraction, and Saliency Alarm."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import bpy
import numpy as np

from .materials import (
    COL_CRIMSON,
    COL_CYAN,
    COL_DIM,
    COL_TEAL,
    MaterialBank,
    add_box,
    add_curve_tube,
    add_label,
    add_sphere,
    ensure_collection,
    keyframe_emission,
    keyframe_loc,
    keyframe_scale,
)
from .stages_1_2 import PulseSpec

Z_BASE = 0.28
VAL_TO_Z = 0.52


def _add_bottom_anchored_bar(
    name: str,
    x: float,
    y: float,
    width: float,
    height: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a 3D bar whose origin sits at its bottom face (Z = Z_BASE)."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, Z_BASE))
    obj = bpy.context.active_object
    obj.name = name
    for v in obj.data.vertices:
        v.co.z += 0.5
    obj.scale = (width, width, max(0.03, height))
    bev = obj.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.02
    bev.segments = 2
    obj.data.materials.append(mat)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)
    return obj


def build_stage3_and_stage4(coll: bpy.types.Collection, bank: MaterialBank) -> List[PulseSpec]:
    """Build Stage 3 (128 monitors) and Stage 4 (Clamped memory, Peer subtraction, Saliency alarm)."""
    pulse_paths: List[PulseSpec] = []

    add_label("Stage3_Header", "3. 128-Monitor Expansion (3x32 + 32 Mean)", (13.6, 2.2, 4.95), 0.34, bank.text_teal, coll)
    add_label("Stage3_Sub", "Per-horizon |e_tilde| + cross-horizon mean |e_bar|", (13.6, 2.2, 4.50), 0.19, bank.text_white, coll)

    add_label("Stage4_Header", "4. Rel.-Trans. Scoring & Alarm", (20.4, 2.2, 4.95), 0.34, bank.text_crimson, coll)
    add_label("Stage4_Sub", "Clamped Memory -> Peer Weighting W + Deadzone -> Softmax Saliency", (20.4, 2.2, 4.50), 0.19, bank.text_white, coll)

    # Dark glass monitor plinth
    add_box("Monitor_Plinth", (13.55, 0.35, 0.18), (4.6, 5.2, 0.20), bank.plinth, coll, bevel=0.03)

    col_xs = [12.20, 13.10, 14.00, 14.90]
    col_names = ["H1 (16)", "H2 (32)", "H3 (64)", "Mean"]
    for cx, cname in zip(col_xs, col_names):
        add_label(f"Col_Lbl_{cname[:2]}", cname, (cx, -2.35, 0.35), 0.17, bank.text_white, coll)

    # Worked 3x4 matrix matching Fig. stage34_signal_walkthrough
    d_raw = np.array([
        [2.4, 2.5, 2.3, 2.4],  # c1 benign
        [2.5, 2.4, 2.4, 2.4],  # c2 benign
        [4.8, 5.0, 4.6, 4.8],  # c3 fault
    ])
    d_clamped = np.maximum(0.0, d_raw - 0.8)  # delta_bar = 0.8 (c3 hits cap)

    hero_ys = [-1.65, -0.85, -0.05]
    hero_labels = ["c1 (benign)", "c2 (benign)", "c3 (fault)"]
    benign_mats = []

    for r in range(3):
        is_fault = (r == 2)
        add_label(
            f"Row_Lbl_c{r+1}",
            hero_labels[r],
            (11.35, hero_ys[r], 0.45),
            0.18,
            bank.text_crimson if is_fault else bank.text_cyan,
            coll,
            align_x="RIGHT",
        )
        for c in range(4):
            base_col = COL_CRIMSON if is_fault else COL_CYAN
            bmat = bank.emissive(f"Mat_Mon_r{r}_c{c}", base_col, strength=2.6 if is_fault else 2.0)
            if not is_fault:
                benign_mats.append(bmat)

            h0 = float(d_raw[r, c] * VAL_TO_Z)
            h1 = float(d_clamped[r, c] * VAL_TO_Z)
            h2 = float(max(0.08, (d_clamped[r, c] - 0.2) * VAL_TO_Z)) if is_fault else 0.05

            bar = _add_bottom_anchored_bar(f"MonBar_r{r}_c{c}", col_xs[c], hero_ys[r], 0.44, h0, bmat, coll)
            # Stage 3 -> Clamped Memory (700..775) -> Peer Subtraction & Deadzone (785..865)
            keyframe_scale(bar, 1, (0.44, 0.44, h0))
            keyframe_scale(bar, 700, (0.44, 0.44, h0))
            keyframe_scale(bar, 770, (0.44, 0.44, h1))
            keyframe_scale(bar, 790, (0.44, 0.44, h1))
            keyframe_scale(bar, 855, (0.44, 0.44, h2))

            if is_fault:
                keyframe_emission(bmat, 780, 2.6, COL_CRIMSON)
                keyframe_emission(bmat, 860, 4.4, COL_CRIMSON)
            else:
                keyframe_emission(bmat, 780, 2.0, COL_CYAN)
                keyframe_emission(bmat, 855, 0.25, COL_DIM)

    # Background context rows representing remaining 29 coordinates (128 monitors total)
    bg_rng = np.random.default_rng(19)
    for r_bg in range(4):
        by = 0.75 + r_bg * 0.62
        for c in range(4):
            bh = float(bg_rng.uniform(0.22, 0.45))
            _add_bottom_anchored_bar(f"BgMon_{r_bg}_{c}", col_xs[c], by, 0.36, bh, bank.dim, coll)
    add_label("BgMon_Lbl", "... remaining 29 coords (128 total)", (13.55, 2.85, 2.95), 0.16, bank.text_white, coll)

    # 4a. Clamped Transition Memory plane + drift cap rail (frames 695..775)
    clamp_mat = bank.glass("Mat_ClampPlane", COL_TEAL, alpha=0.28)
    clamp_plane = add_box("Clamp_Memory_Plane", (13.55, -0.85, Z_BASE + 0.05), (4.1, 2.1, 0.04), clamp_mat, coll, bevel=0.005)
    cap_z = Z_BASE + 0.8 * VAL_TO_Z
    add_label("Clamp_Cap_Lbl", "Clamped Cap (tau_drift)", (15.72, -1.65, cap_z + 0.12), 0.16, bank.text_teal, coll, align_x="LEFT")
    keyframe_loc(clamp_plane, 1, (13.55, -0.85, Z_BASE + 0.02))
    keyframe_loc(clamp_plane, 695, (13.55, -0.85, Z_BASE + 0.02))
    keyframe_loc(clamp_plane, 765, (13.55, -0.85, cap_z))
    keyframe_loc(clamp_plane, 860, (13.55, -0.85, Z_BASE + 0.02))

    # Static glowing cap frame bar showing the upper clamp limit
    cap_pts = [
        (11.55, -1.92, cap_z),
        (15.55, -1.92, cap_z),
        (15.55, 0.25, cap_z),
        (11.55, 0.25, cap_z),
    ]
    add_curve_tube("Clamp_Cap_Frame", cap_pts, 0.016, bank.teal, coll, cyclic=True)

    # 4b. Peer Correlation Arcs W (c1 <-> c2) & Deadzone Floor (frames 775..865)
    peer_arc_mat = bank.emissive("Mat_PeerArcs", COL_TEAL, strength=0.1)
    for c_idx, cx in enumerate(col_xs):
        arc_pts = [
            (cx, hero_ys[0], Z_BASE + 0.88),
            (cx, 0.5 * (hero_ys[0] + hero_ys[1]), Z_BASE + 1.62),
            (cx, hero_ys[1], Z_BASE + 0.88),
        ]
        add_curve_tube(f"Peer_Arc_c1c2_{c_idx}", arc_pts, 0.026, peer_arc_mat, coll)
        add_sphere(f"Peer_Node_c1c2_{c_idx}", arc_pts[1], 0.065, peer_arc_mat, coll, segments=10, rings=8)
    keyframe_emission(peer_arc_mat, 1, 0.05, COL_TEAL)
    keyframe_emission(peer_arc_mat, 775, 0.05, COL_TEAL)
    keyframe_emission(peer_arc_mat, 800, 3.8, COL_TEAL)
    keyframe_emission(peer_arc_mat, 875, 1.5, COL_TEAL)
    add_label("Peer_W_Lbl", "Peer Subtraction W: c1 <-> c2 | Deadzone tau_peer", (13.55, -2.95, 0.14), 0.17, bank.text_teal, coll)

    # 4c. Softmax Saliency Conduits -> Causal Oscilloscope & Alarm Beacon (X = 17.5..23.2)
    saliency_rail_mats = []
    for c_idx, cx in enumerate(col_xs):
        rmat = bank.emissive(f"Mat_SaliencyRail_{c_idx}", COL_CRIMSON, strength=0.2)
        saliency_rail_mats.append(rmat)
        r_pts = [
            (cx, hero_ys[2], Z_BASE + 1.95),
            (16.3, -0.1, 2.25 - 0.12 * c_idx),
            (18.0, 0.0, 1.95),
        ]
        add_curve_tube(f"Saliency_Conduit_{c_idx}", r_pts, 0.026, rmat, coll)
        keyframe_emission(rmat, 1, 0.15, COL_CRIMSON)
        keyframe_emission(rmat, 860, 0.15, COL_CRIMSON)
        keyframe_emission(rmat, 895, 3.8, COL_CRIMSON)
        pulse_paths.append((f"S4_Sal_{c_idx}", r_pts, COL_CRIMSON, 865 + c_idx * 6, 980))

    add_label("Saliency_Lbl", "Softmax Saliency\n0.5*L2 + 0.5*Peak-RMS", (16.9, -0.5, 2.80), 0.18, bank.text_crimson, coll)

    # Oscilloscope Display Panel (X = 20.6, Y = 0.0, Z = 1.95)
    panel_x, panel_y, panel_z = 20.6, 0.0, 1.95
    add_box("Score_Panel_Frame", (panel_x, panel_y, panel_z), (4.6, 0.22, 2.8), bank.glass_dark, coll, bevel=0.04)
    add_label("Score_Panel_Title", "Causal Score s(tau) vs. theta_99.5", (panel_x - 0.55, -0.25, 3.55), 0.20, bank.text_white, coll)

    # Threshold line inside oscilloscope (z = 2.22)
    thresh_z = 2.22
    add_curve_tube("Score_Threshold_Line", [(18.55, -0.14, thresh_z), (22.65, -0.14, thresh_z)], 0.018, bank.crimson, coll)
    add_label("Threshold_Lbl", "theta_99.5", (22.75, -0.18, thresh_z), 0.16, bank.text_crimson, coll, align_x="LEFT")

    # Causal score curve s(tau): teal baseline segment + crimson fault-spike segment
    xs_score = np.linspace(18.6, 22.5, 48)
    u_sc = np.linspace(0.0, 1.0, 48)
    score_z = 0.95 + 0.06 * np.sin(u_sc * 18.0) + 2.05 * np.exp(-((u_sc - 0.78) / 0.055) ** 2)
    score_pts = [(float(xs_score[i]), -0.15, float(score_z[i])) for i in range(len(xs_score))]
    split_i = 31
    add_curve_tube("Causal_Score_Base", score_pts[: split_i + 1], 0.032, bank.teal, coll)
    spike_mat = bank.emissive("Mat_ScoreSpike", COL_CRIMSON, strength=1.2)
    add_curve_tube("Causal_Score_Spike", score_pts[split_i:], 0.034, spike_mat, coll)
    keyframe_emission(spike_mat, 1, 1.2, COL_TEAL)
    keyframe_emission(spike_mat, 895, 1.4, COL_TEAL)
    keyframe_emission(spike_mat, 930, 3.8, COL_CRIMSON)

    # Moving causal cursor marker along score curve
    cursor = add_sphere("Score_Cursor", score_pts[0], 0.11, bank.crimson, coll)
    for step_idx, pt_idx in enumerate(range(0, len(score_pts), 3)):
        f_cur = 870 + step_idx * 7
        keyframe_loc(cursor, f_cur, score_pts[pt_idx])
    keyframe_loc(cursor, 985, score_pts[int(0.78 * (len(score_pts) - 1))])

    # Status Beacon: right corner above oscilloscope, clear of Stage 4 header
    beacon_mat = bank.emissive("Mat_AlarmBeacon", COL_TEAL, strength=1.6)
    beacon = add_sphere("Alarm_Beacon", (21.95, -0.22, 3.55), 0.19, beacon_mat, coll)
    add_label("Alarm_Beacon_Lbl", "ALARM", (22.25, -0.22, 3.55), 0.21, bank.text_crimson, coll, align_x="LEFT")

    keyframe_emission(beacon_mat, 1, 1.4, COL_TEAL)
    keyframe_emission(beacon_mat, 905, 1.4, COL_TEAL)
    keyframe_emission(beacon_mat, 922, 6.0, COL_CRIMSON)
    keyframe_emission(beacon_mat, 955, 3.2, COL_CRIMSON)
    keyframe_emission(beacon_mat, 985, 6.2, COL_CRIMSON)

    keyframe_scale(beacon, 905, (1.0, 1.0, 1.0))
    keyframe_scale(beacon, 922, (1.35, 1.35, 1.35))
    keyframe_scale(beacon, 960, (1.10, 1.10, 1.10))
    keyframe_scale(beacon, 985, (1.30, 1.30, 1.30))

    return pulse_paths
