"""Right panel: live 32-dimensional LayerNorm output vector z_ctx (healthy vs. fault)."""

from __future__ import annotations

import numpy as np
import bpy

from .canvas import (
    COL_CRIMSON,
    COL_CYAN,
    COL_VIOLET,
    OrthoPalette,
    add_box_2d,
    add_card,
    add_line,
    add_text,
    keyframe_emission,
    keyframe_loc,
    keyframe_scale,
    set_visible_window,
)

FAULT_SPIKE_DIMS = {3, 11, 14, 22, 29}


def _make_unit_sphere_vectors() -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic zero-mean, unit-std 32-dim vectors for healthy & fault states."""
    rng = np.random.default_rng(42)
    raw_norm = rng.normal(0.0, 0.55, size=32)
    z_norm = (raw_norm - raw_norm.mean()) / (raw_norm.std() + 1e-8)

    raw_fault = raw_norm.copy() * 0.45
    for idx, amp in zip(sorted(FAULT_SPIKE_DIMS), [2.1, 2.4, -2.0, 2.3, 1.9]):
        raw_fault[idx] = amp
    z_fault = (raw_fault - raw_fault.mean()) / (raw_fault.std() + 1e-8)
    return z_norm, z_fault


def build_latent_panel(coll: bpy.types.Collection, pal: OrthoPalette, frame_end: int = 840) -> None:
    """Build Right Panel (X in [+4.35, +8.45]): 32 bidirectional LayerNorm bars."""
    add_card("Latent_Card", 4.35, 8.45, -4.25, 3.55, pal, coll)
    add_text("Lat_Title", "3. Output z_ctx (D=32)", 6.40, 3.22, 0.25, pal.text_violet, coll)
    add_text("Lat_Sub", "Centered + LayerNorm (mean=0, std=1)", 6.40, 2.90, 0.145, pal.text_muted, coll)

    z_norm, z_fault = _make_unit_sphere_vectors()
    scale_x = 0.19

    col_specs = [(0, 4.48, 5.48), (16, 6.53, 7.53)]
    for start_dim, x_lbl, x_zero in col_specs:
        add_line(f"Lat_ZeroAxis_{start_dim}", [(x_zero, 0.03, 2.52), (x_zero, 0.03, -3.18)], 0.008, pal.axis_line, coll)

    for dim in range(32):
        col_i = dim // 16
        row_i = dim % 16
        _, x_lbl, x_zero = col_specs[col_i]
        rz = 2.35 - row_i * 0.36
        is_spike = dim in FAULT_SPIKE_DIMS

        add_text(
            f"Lat_DimLbl_{dim:02d}",
            f"{dim:02d}",
            x_lbl,
            rz,
            0.11,
            pal.text_crimson if is_spike else pal.text_muted,
            coll,
            align_x="LEFT",
        )

        bmat = pal.emissive(f"Mat_ZBar_{dim:02d}", COL_CYAN, strength=1.2)
        bar = add_box_2d(f"ZBar_{dim:02d}", x_zero, rz, 1.0, 0.21, bmat, coll, y=0.0, depth=0.04, bevel=0.01)

        v0 = float(z_norm[dim]) * scale_x
        v1 = float(z_fault[dim]) * scale_x

        # Idle zero -> Beat 5a healthy baseline (f 685..735) -> Beat 5b fault spike (f 750..800)
        keyframe_loc(bar, 1, (x_zero, 0.0, rz))
        keyframe_scale(bar, 1, (0.02, 1.0, 1.0))
        keyframe_loc(bar, 685, (x_zero, 0.0, rz))
        keyframe_scale(bar, 685, (0.02, 1.0, 1.0))

        keyframe_loc(bar, 735, (x_zero + 0.5 * v0, 0.0, rz))
        keyframe_scale(bar, 735, (max(0.02, abs(v0)), 1.0, 1.0))
        keyframe_emission(bmat, 735, 1.7, COL_CYAN if v0 >= 0 else COL_VIOLET)

        keyframe_loc(bar, 750, (x_zero + 0.5 * v0, 0.0, rz))
        keyframe_scale(bar, 750, (max(0.02, abs(v0)), 1.0, 1.0))
        keyframe_emission(bmat, 750, 1.7, COL_CYAN if v0 >= 0 else COL_VIOLET)

        keyframe_loc(bar, 800, (x_zero + 0.5 * v1, 0.0, rz))
        keyframe_scale(bar, 800, (max(0.02, abs(v1)), 1.0, 1.0))
        if is_spike:
            keyframe_emission(bmat, 800, 3.0, COL_CRIMSON)
        else:
            keyframe_emission(bmat, 800, 1.1, COL_CYAN if v1 >= 0 else COL_VIOLET)

        # Numeric value badge snug at the tip of the 5 fault-sensitive coordinates
        if is_spike:
            pos_n = z_norm[dim] >= 0
            val_norm = add_text(
                f"ZVal_Norm_{dim:02d}",
                f"{z_norm[dim]:+.2f}",
                x_zero + v0 + (0.06 if pos_n else -0.06),
                rz,
                0.095,
                pal.text_cyan,
                coll,
                align_x="LEFT" if pos_n else "RIGHT",
            )
            set_visible_window(val_norm, 730, 765, frame_end)

            pos_f = z_fault[dim] >= 0
            val_fault = add_text(
                f"ZVal_Fault_{dim:02d}",
                f"{z_fault[dim]:+.2f}",
                x_zero + v1 + (0.06 if pos_f else -0.06),
                rz,
                0.10,
                pal.text_crimson,
                coll,
                align_x="LEFT" if pos_f else "RIGHT",
            )
            set_visible_window(val_fault, 790, frame_end + 1, frame_end)

    # Bottom status badge inside Right Panel
    add_card("Lat_Status_Box", 4.55, 8.25, -4.05, -3.42, pal, coll, y=0.10)
    st_wait = add_text("Lat_Status_Wait", "Awaiting encoder pass...", 6.40, -3.73, 0.14, pal.text_muted, coll)
    st_norm = add_text("Lat_Status_Norm", "Healthy Baseline Pattern (z_ctx)", 6.40, -3.73, 0.145, pal.text_cyan, coll)
    st_fault = add_text("Lat_Status_Fault", "Fault Signature Captured -> Stage 2", 6.40, -3.73, 0.142, pal.text_crimson, coll)
    set_visible_window(st_wait, 1, 690, frame_end)
    set_visible_window(st_norm, 690, 755, frame_end)
    set_visible_window(st_fault, 755, frame_end + 1, frame_end)
