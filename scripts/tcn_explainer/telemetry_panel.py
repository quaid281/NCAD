"""Left panel: 6-channel telemetry stream & sliding 16-step inspection slice."""

from __future__ import annotations

import numpy as np
import bpy

from .canvas import (
    COL_AMBER,
    COL_CRIMSON,
    COL_CYAN,
    OrthoPalette,
    add_box_2d,
    add_card,
    add_line,
    add_text,
    keyframe_emission,
    keyframe_loc,
    keyframe_scale,
)

# Shared 16-step numeric window extracted from ch6 (Bearing* fault sensor)
INPUT_VALUES_16 = [0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.3, 0.2, 0.1, 0.2, 0.4, 2.8, 0.3]


def build_telemetry_panel(coll: bpy.types.Collection, pal: OrthoPalette) -> None:
    """Build Left Panel (X in [-8.45, -4.15]): 6 sensor channels + scanning window."""
    add_card("Telemetry_Card", -8.45, -4.15, -4.25, 3.55, pal, coll)
    add_text("Tel_Title", "1. Multi-Channel Input (T x K)", -6.30, 3.22, 0.25, pal.text_cyan, coll)
    add_text("Tel_Sub", "6 of K sensors shown (256-step context)", -6.30, 2.90, 0.145, pal.text_muted, coll)

    labels = ["ch1 Temp", "ch2 Press", "ch3 Vib", "ch4 Curr", "ch5 Flow", "ch6 Fault*"]
    z_centers = [2.25, 1.35, 0.45, -0.45, -1.35, -2.55]
    xs = np.linspace(-7.35, -4.45, 72)
    u = np.linspace(0.0, 1.0, 72)
    rng = np.random.default_rng(11)

    for ch in range(6):
        is_fault = ch == 5
        zc = z_centers[ch]
        add_line(f"Tel_Axis_{ch}", [(-7.38, 0.04, zc), (-4.42, 0.04, zc)], 0.006, pal.axis_line, coll)
        add_text(
            f"Tel_Lbl_{ch}",
            labels[ch],
            -7.50,
            zc,
            0.145,
            pal.text_crimson if is_fault else pal.text_muted,
            coll,
            align_x="RIGHT",
        )
        if not is_fault:
            phase = ch * 0.9
            drift = 0.14 * (1.0 / (1.0 + np.exp(-10.0 * (u - 0.55))))
            wave = 0.16 * np.sin(2.5 * np.pi * u + phase) + 0.04 * rng.standard_normal(len(u))
            ys_val = drift + wave
            pts = [(float(xs[i]), 0.0, float(zc + ys_val[i])) for i in range(len(xs))]
            mat = pal.cyan if ch % 2 == 0 else pal.teal
        else:
            # Last 16 points match INPUT_VALUES_16 cleanly scaled so the spike at t-1 pops
            tail = np.array(INPUT_VALUES_16, dtype=float) * 0.24
            head = 0.05 * np.ones(len(xs) - 16) + 0.025 * rng.standard_normal(len(xs) - 16)
            vals = np.concatenate([head, tail])
            pts = [(float(xs[i]), 0.0, float(zc - 0.12 + vals[i])) for i in range(len(xs))]
            mat = pal.crimson
        add_line(f"Tel_Curve_{ch}", pts, 0.018 if is_fault else 0.014, mat, coll)

    add_text("Tel_Note_Drift", "Routine oscillations + mild coupled rise", -5.90, -1.85, 0.125, pal.text_cyan, coll)
    add_text("Tel_Note_Slice", "Zoom: last 16 steps of ch6 ->", -5.90, -3.55, 0.135, pal.text_amber, coll)

    # Beat 1 (f 1..155): sliding inspection window sweeps across all 6 channels, then zooms onto ch6 tail
    scan_box = add_box_2d("Tel_ScanBox", -6.85, -0.05, 0.85, 5.45, pal.glass_cyan, coll, y=-0.03, depth=0.04, bevel=0.015)
    keyframe_loc(scan_box, 1, (-6.85, -0.03, -0.05))
    keyframe_scale(scan_box, 1, (1.0, 1.0, 1.0))
    keyframe_loc(scan_box, 95, (-4.95, -0.03, -0.05))
    keyframe_scale(scan_box, 95, (1.0, 1.0, 1.0))
    keyframe_loc(scan_box, 145, (-4.82, -0.03, -2.42))
    keyframe_scale(scan_box, 145, (0.95, 1.0, 0.22))

    # Glowing bridge arrow from ch6 slice -> Discretized input row in Center Panel
    bridge_mat = pal.emissive("Mat_TelBridge", COL_AMBER, strength=0.6)
    add_line("Tel_to_TCN_Bridge", [(-4.42, -0.01, -2.42), (-3.92, -0.01, -2.95), (-3.50, -0.01, -3.35)], 0.016, bridge_mat, coll)
    keyframe_emission(bridge_mat, 1, 0.4, COL_AMBER)
    keyframe_emission(bridge_mat, 130, 0.4, COL_AMBER)
    keyframe_emission(bridge_mat, 155, 3.0, COL_AMBER)
    keyframe_emission(bridge_mat, 210, 1.4, COL_AMBER)
