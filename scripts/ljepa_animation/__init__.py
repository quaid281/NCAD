"""Modular Blender 5.3 animation builder for the L-JEPA 4-stage architecture tour."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .camera_and_render import (
    animate_camera_tour,
    animate_data_pulses,
    configure_ffmpeg_output,
)
from .materials import (
    MaterialBank,
    add_label,
    clear_scene,
    ensure_collection,
    setup_studio_floor_and_lights,
    setup_world_and_render,
)
from .stages_1_2 import build_stage1_and_stage2, build_zone0_telemetry
from .stages_3_4 import build_stage3_and_stage4


def build_ljepa_scene(
    save_blend_path: Optional[str | Path] = None,
    mp4_path: Optional[str | Path] = None,
    render_anim: bool = False,
    frame_end: int = 1080,
) -> dict:
    """Construct the complete 4-stage L-JEPA 3D animated scene in Blender 5.3."""
    import math
    import bpy

    clear_scene()
    setup_world_and_render(fps=30, frame_start=1, frame_end=frame_end, width=1920, height=1080)

    bank = MaterialBank()
    env_coll = ensure_collection("00_Studio_Environment")
    z0_coll = ensure_collection("01_Zone0_Telemetry")
    s12_coll = ensure_collection("02_Stages_1_2_JEPA_ZCA")
    s34_coll = ensure_collection("03_Stages_3_4_Monitors_Scoring")
    cam_coll = ensure_collection("04_Camera_and_Pulses")

    setup_studio_floor_and_lights(env_coll, bank)

    # Hero scene banner above the optical bench
    add_label(
        "Hero_Title",
        "L-JEPA: 4-Stage Causal Anomaly Architecture",
        (3.8, 1.4, 6.65),
        0.62,
        bank.text_white,
        env_coll,
        rot=(math.radians(78), 0.0, 0.0),
    )
    add_label(
        "Hero_Subtitle",
        "Window Split (256+64) -> Multiscale TCN & EMA -> Parallel Predictor & ZCA -> 128 Monitors & Rel.-Trans.",
        (3.8, 1.4, 5.85),
        0.27,
        bank.text_cyan,
        env_coll,
        rot=(math.radians(78), 0.0, 0.0),
    )

    pulse_paths = []
    pulse_paths.extend(build_zone0_telemetry(z0_coll, bank))
    pulse_paths.extend(build_stage1_and_stage2(s12_coll, bank))
    pulse_paths.extend(build_stage3_and_stage4(s34_coll, bank))

    animate_data_pulses(pulse_paths, cam_coll, bank, frame_end=frame_end)
    animate_camera_tour(cam_coll, frame_end=frame_end)

    if mp4_path is not None:
        mp4_file = Path(mp4_path)
        mp4_file.parent.mkdir(parents=True, exist_ok=True)
        configure_ffmpeg_output(str(mp4_file))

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


__all__ = ["build_ljepa_scene"]
