"""Modular Blender 5.3 builder for Episode 1: First-Principles Causal Dilated TCN."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .canvas import (
    OrthoPalette,
    add_box_2d,
    add_text,
    clear_scene,
    configure_mp4_output,
    ensure_collection,
    set_visible_window,
    setup_ortho_scene,
)
from .latent_panel import build_latent_panel
from .tcn_math_panel import build_tcn_math_panel
from .telemetry_panel import build_telemetry_panel


def build_tcn_explainer_scene(
    save_blend_path: Optional[str | Path] = None,
    mp4_path: Optional[str | Path] = None,
    render_anim: bool = False,
    frame_end: int = 840,
) -> dict:
    """Build the 2.5D orthographic Episode 1 TCN explainer in Blender 5.3."""
    import bpy

    clear_scene()
    setup_ortho_scene(fps=30, frame_end=frame_end)

    pal = OrthoPalette()
    bg_coll = ensure_collection("01_Backdrop_Header")
    tel_coll = ensure_collection("02_Telemetry_Panel")
    tcn_coll = ensure_collection("03_TCN_Math_Panel")
    lat_coll = ensure_collection("04_Latent_32D_Panel")

    # Dark backdrop plane behind everything
    add_box_2d("Backdrop_Canvas", 0.0, 0.0, 19.0, 11.0, pal.bg_plane, bg_coll, y=0.35, depth=0.05, bevel=0.0)

    # Top title + beat indicator bar
    add_text(
        "Ep1_MainTitle",
        "L-JEPA First Principles: How the Causal Dilated TCN Encodes Telemetry -> 32-Dim z_ctx",
        0.0, 4.42, 0.28, pal.text_white, bg_coll,
    )
    beat_labels = [
        ("Step 1/5: Multi-channel sensor window & localized fault spike", pal.text_cyan, 1, 160),
        ("Step 2/5: Causal k=5 convolution arithmetic (strictly <= t, zero future leakage)", pal.text_amber, 160, 345),
        ("Step 3/5: Exponential dilation tree (d = 1, 2, 4, 8) expands receptive span to 61 steps", pal.text_violet, 345, 545),
        ("Step 4/5: Shallow-tap skip (t0, t1, t2) preserves fast transients alongside deep features", pal.text_teal, 545, 680),
        ("Step 5/5: Pooling + LayerNorm populates the 32-dimensional output vector z_ctx", pal.text_crimson, 680, frame_end + 1),
    ]
    for b_i, (btxt, bmat, f0, f1) in enumerate(beat_labels):
        bobj = add_text(f"Beat_Sub_{b_i}", btxt, 0.0, 3.96, 0.175, bmat, bg_coll)
        set_visible_window(bobj, f0, f1, frame_end)

    build_telemetry_panel(tel_coll, pal)
    build_tcn_math_panel(tcn_coll, pal, frame_end=frame_end)
    build_latent_panel(lat_coll, pal, frame_end=frame_end)

    if mp4_path is not None:
        mp4_file = Path(mp4_path)
        mp4_file.parent.mkdir(parents=True, exist_ok=True)
        configure_mp4_output(str(mp4_file))

    if save_blend_path is not None:
        blend_file = Path(save_blend_path)
        blend_file.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_file))

    if render_anim:
        bpy.ops.render.render(animation=True)

    return {
        "objects": len(bpy.data.objects),
        "frame_end": frame_end,
        "save_blend_path": str(save_blend_path) if save_blend_path else None,
        "mp4_path": str(mp4_path) if mp4_path else None,
    }


__all__ = ["build_tcn_explainer_scene"]
