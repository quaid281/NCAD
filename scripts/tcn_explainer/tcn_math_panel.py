"""Center panel: exact k=5 causal arithmetic, 4-layer dilated tree, and shallow-tap skip."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import bpy

from .canvas import (
    COL_AMBER,
    COL_CRIMSON,
    COL_CYAN,
    COL_TEAL,
    COL_TILE_IDLE,
    COL_VIOLET,
    OrthoPalette,
    add_box_2d,
    add_card,
    add_line,
    add_text,
    keyframe_emission,
    keyframe_loc,
    set_visible_window,
)
from .telemetry_panel import INPUT_VALUES_16

KERNEL_W = [0.1, 0.2, 0.2, 0.4, 0.5]
TILE_X0 = -2.65
TILE_DX = 0.40
TILE_W = 0.34
ROW_ZS = [-3.35, -2.20, -1.05, 0.10, 1.25]  # Input, L1(d=1), L2(d=2), L3(d=4), L4(d=8)


def _gelu(v: float) -> float:
    return 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))


def _tile_x(idx: int) -> float:
    return TILE_X0 + idx * TILE_DX


def _build_callout_banners(coll: bpy.types.Collection, pal: OrthoPalette, frame_end: int) -> None:
    """Create non-overlapping timed callout equations/captions in the top banner box."""
    add_card("TCN_Callout_Box", -3.72, 3.92, 2.04, 2.86, pal, coll, y=0.10)

    # Beat 1
    b1 = add_text(
        "Callout_B1",
        "Causal rule: y(t) reads ONLY past & current steps <= t (no future leakage)",
        0.10, 2.45, 0.145, pal.text_cyan, coll,
    )
    set_visible_window(b1, 1, 160, frame_end)

    # Beat 2: 4 exact k=5 convolution stops (idx 9, 11, 13, 15)
    stops = [(9, 160, 205), (11, 205, 250), (13, 250, 295), (15, 295, 345)]
    for s_i, (idx, f0, f1) in enumerate(stops):
        win = INPUT_VALUES_16[idx - 4 : idx + 1]
        dot_val = sum(w * x for w, x in zip(KERNEL_W, win))
        out_val = _gelu(dot_val)
        offset = 15 - idx
        t_lbl = "t" if offset == 0 else f"t-{offset}"
        terms = "+".join(f"{w:.1f}({x:.1f})" for w, x in zip(KERNEL_W, win))
        l1 = add_text(
            f"Callout_B2_L1_{s_i}",
            f"Causal k=5 Kernel @ {t_lbl}:   w = [0.1, 0.2, 0.2, 0.4, 0.5]",
            0.10, 2.64, 0.145, pal.text_amber, coll,
        )
        l2 = add_text(
            f"Callout_B2_L2_{s_i}",
            f"w . x = {terms} = {dot_val:.2f}   ->   GELU = {out_val:.2f}",
            0.10, 2.27, 0.138, pal.text_crimson if idx == 15 else pal.text_white, coll,
        )
        set_visible_window(l1, f0, f1, frame_end)
        set_visible_window(l2, f0, f1, frame_end)

    # Beat 3: 4 dilation stages
    dil_specs = [
        ("Layer 1 (d=1): adjacent 5-step window  |  Receptive span = 5 steps", pal.text_cyan, 345, 395),
        ("Layer 2 (d=2): skips every 2nd cell    |  Receptive span = 13 steps", pal.text_teal, 395, 445),
        ("Layer 3 (d=4): skips every 4th cell    |  Receptive span = 29 steps", pal.text_amber, 445, 495),
        ("Layer 4 (d=8): long-range context      |  Receptive span = 61 steps", pal.text_violet, 495, 545),
    ]
    for d_i, (msg, mat, f0, f1) in enumerate(dil_specs):
        dt = add_text(f"Callout_B3_{d_i}", msg, 0.10, 2.45, 0.148, mat, coll)
        set_visible_window(dt, f0, f1, frame_end)

    # Beat 4 & Beat 5
    b4 = add_text(
        "Callout_B4",
        "Shallow-Tap Skip (t0, t1, t2): preserves fast spikes that deep layers smooth",
        0.10, 2.45, 0.142, pal.text_teal, coll,
    )
    set_visible_window(b4, 545, 680, frame_end)

    b5 = add_text(
        "Callout_B5",
        "Pooling (last, max, mean, std) + Tap Fusion  ->  Normalized 32-dim z_ctx",
        0.10, 2.45, 0.145, pal.text_violet, coll,
    )
    set_visible_window(b5, 680, frame_end + 1, frame_end)


def build_tcn_math_panel(coll: bpy.types.Collection, pal: OrthoPalette, frame_end: int = 840) -> None:
    """Build Center Panel (X in [-3.95, +4.10]): 16-step numeric row, L1..L4, dilation tree, taps."""
    add_card("TCN_Card", -3.95, 4.10, -4.25, 3.55, pal, coll)
    add_text("TCN_Title", "2. Causal Dilated TCN (k=5, d = 1, 2, 4, 8)", 0.08, 3.22, 0.25, pal.text_amber, coll)

    _build_callout_banners(coll, pal, frame_end)

    row_labels = [
        ("Input x", pal.text_white),
        ("L1  d=1", pal.text_cyan),
        ("L2  d=2", pal.text_teal),
        ("L3  d=4", pal.text_amber),
        ("L4  d=8", pal.text_violet),
    ]
    for r_idx, ((rlbl, rmat), rz) in enumerate(zip(row_labels, ROW_ZS)):
        add_text(f"TCN_RowLbl_{r_idx}", rlbl, -3.82, rz, 0.145, rmat, coll, align_x="LEFT")

    # Time axis ticks below Input row
    for idx in range(16):
        tx = _tile_x(idx)
        if idx in (0, 5, 9, 11, 13, 14, 15):
            tlbl = "t" if idx == 15 else f"t-{15 - idx}"
            add_text(f"Tick_{idx}", tlbl, tx, -3.72, 0.105, pal.text_crimson if idx == 14 else pal.text_muted, coll)

    # Future blocked wall strictly to the right of t (index 15)
    add_line("Future_Line", [(3.58, -0.02, -3.65), (3.58, -0.02, 1.58)], 0.015, pal.crimson, coll)
    add_text("Future_Lbl", "NO FUTURE", 3.58, -3.86, 0.10, pal.text_crimson, coll)

    # Build 5 rows x 16 tiles with individual animated materials for active illumination
    tile_mats: Dict[Tuple[int, int], bpy.types.Material] = {}
    for r_idx, rz in enumerate(ROW_ZS):
        for idx in range(16):
            tx = _tile_x(idx)
            is_spike = r_idx == 0 and idx == 14
            base_col = (0.52, 0.05, 0.14, 1.0) if is_spike else COL_TILE_IDLE
            tmat = pal.emissive(f"Mat_Tile_r{r_idx}_c{idx}", base_col, strength=0.95 if is_spike else 0.05)
            tile_mats[(r_idx, idx)] = tmat
            add_box_2d(f"Tile_r{r_idx}_c{idx}", tx, rz, TILE_W, TILE_W, tmat, coll, y=0.0, depth=0.05, bevel=0.015)

            if r_idx == 0:
                val_txt = f"{INPUT_VALUES_16[idx]:.1f}"
                add_text(
                    f"InVal_{idx}",
                    val_txt,
                    tx,
                    rz,
                    0.115,
                    pal.text_white if is_spike else pal.text_cyan,
                    coll,
                )

    # Beat 2: sliding k=5 causal bracket over Input row + live GELU output values in L1
    bracket_w = 4 * TILE_DX + TILE_W + 0.08
    bracket = add_box_2d("Kernel_Bracket", _tile_x(7), ROW_ZS[0], bracket_w, TILE_W + 0.10, pal.glass_amber, coll, y=-0.03, depth=0.04, bevel=0.015)
    set_visible_window(bracket, 160, 345, frame_end)

    stops = [(9, 160, 205), (11, 205, 250), (13, 250, 295), (15, 295, 345)]
    for idx, f0, f1 in stops:
        cx = _tile_x(idx - 2)
        keyframe_loc(bracket, f0, (cx, -0.03, ROW_ZS[0]))
        keyframe_loc(bracket, f1 - 8, (cx, -0.03, ROW_ZS[0]))

        win = INPUT_VALUES_16[idx - 4 : idx + 1]
        out_val = _gelu(sum(w * x for w, x in zip(KERNEL_W, win)))
        l1_txt = add_text(
            f"L1_CompVal_{idx}",
            f"{out_val:.2f}",
            _tile_x(idx),
            ROW_ZS[1],
            0.112,
            pal.text_crimson if idx == 15 else pal.text_white,
            coll,
        )
        set_visible_window(l1_txt, f0 + 10, 545, frame_end)

        # Highlight target L1 cell (kept moderate brightness so numeric GELU text stays razor-sharp)
        l1_mat = tile_mats[(1, idx)]
        keyframe_emission(l1_mat, f0, 0.05, COL_TILE_IDLE)
        keyframe_emission(l1_mat, f0 + 12, 0.85 if idx == 15 else 0.70, (0.58, 0.07, 0.16, 1.0) if idx == 15 else (0.05, 0.42, 0.54, 1.0))
        for src in range(idx - 4, idx + 1):
            if src != 14:
                smat = tile_mats[(0, src)]
                keyframe_emission(smat, f0, 0.05, COL_TILE_IDLE)
                keyframe_emission(smat, f0 + 8, 0.65, (0.48, 0.30, 0.02, 1.0))
                keyframe_emission(smat, f1, 0.05, COL_TILE_IDLE)

    # Beat 3: 4-Layer Exponential Dilation Tree targeting column t (idx = 15)
    dilations = [(1, COL_CYAN, 350, 395), (2, COL_TEAL, 400, 445), (4, COL_AMBER, 450, 495), (8, COL_VIOLET, 500, 545)]
    for layer_idx, (dil, col, f0, f1) in enumerate(dilations, start=1):
        src_indices = [15 - m * dil for m in range(5) if 15 - m * dil >= 0]
        arr_mat = pal.emissive(f"Mat_DilArr_L{layer_idx}", col, strength=0.05)
        keyframe_emission(arr_mat, 1, 0.02, col)
        keyframe_emission(arr_mat, f0 - 5, 0.02, col)
        keyframe_emission(arr_mat, f0 + 10, 2.4, col)
        keyframe_emission(arr_mat, 680, 1.2, col)

        z_src = ROW_ZS[layer_idx - 1] + 0.17
        z_dst = ROW_ZS[layer_idx] - 0.17
        x_dst = _tile_x(15)
        for s_idx in src_indices:
            arr_obj = add_line(f"DilArr_L{layer_idx}_{s_idx}", [(_tile_x(s_idx), 0.03, z_src), (x_dst, 0.03, z_dst)], 0.012, arr_mat, coll)
            set_visible_window(arr_obj, f0, frame_end + 1, frame_end)
            s_mat = tile_mats[(layer_idx - 1, s_idx)]
            if not (layer_idx == 1 and s_idx == 14):
                keyframe_emission(s_mat, f0 - 4, 0.05, COL_TILE_IDLE)
                keyframe_emission(s_mat, f0 + 8, 0.50 if layer_idx == 1 else 1.2, (0.04, 0.34, 0.42, 1.0) if layer_idx == 1 else col)
        d_mat = tile_mats[(layer_idx, 15)]
        if layer_idx > 1:
            keyframe_emission(d_mat, f0 - 4, 0.05, COL_TILE_IDLE)
            keyframe_emission(d_mat, f0 + 12, 1.8, col)

    # Beat 4: Shallow-Tap Skip Readout (t0=Input, t1=L2, t2=L4) -> Fusion Gate -> Right Panel
    tap_mat = pal.emissive("Mat_TapSkip", COL_TEAL, strength=0.05)
    keyframe_emission(tap_mat, 1, 0.05, COL_TEAL)
    keyframe_emission(tap_mat, 540, 0.05, COL_TEAL)
    keyframe_emission(tap_mat, 565, 2.8, COL_TEAL)
    keyframe_emission(tap_mat, 685, 1.5, COL_TEAL)

    tap_sources = [(0, "t0"), (2, "t1"), (4, "t2")]
    fusion_pos = (3.85, -0.01, -0.35)
    for row_i, tname in tap_sources:
        sz = ROW_ZS[row_i]
        add_line(f"TapRail_{tname}", [(_tile_x(15) + 0.17, -0.01, sz), (3.85, -0.01, sz), fusion_pos], 0.016, tap_mat, coll)
        add_text(f"TapLbl_{tname}", tname, 3.85, sz + 0.18, 0.11, pal.text_teal, coll)

    gate_mat = pal.emissive("Mat_TapGate", (0.03, 0.28, 0.28, 1.0), strength=0.45)
    add_box_2d("Fusion_Gate", 3.85, -0.35, 0.42, 0.58, gate_mat, coll, y=-0.02, depth=0.06, bevel=0.02)
    add_text("Fusion_Lbl", "Tap\nFuse", 3.85, -0.35, 0.105, pal.text_white, coll)

    # Output rail from TCN Center Panel -> 32-dim Latent Panel
    out_mat = pal.emissive("Mat_TCNOutRail", COL_VIOLET, strength=0.1)
    add_line("TCN_to_Latent_Rail", [(4.03, -0.01, -0.35), (4.42, -0.01, -0.35)], 0.020, out_mat, coll)
    keyframe_emission(out_mat, 1, 0.1, COL_VIOLET)
    keyframe_emission(out_mat, 665, 0.1, COL_VIOLET)
    keyframe_emission(out_mat, 695, 3.0, COL_VIOLET)
