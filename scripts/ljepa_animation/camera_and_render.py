"""Camera choreography, data-packet pulse animation, and H.264 MP4 render settings."""

from __future__ import annotations

from typing import List

import bpy
import numpy as np

from .materials import add_sphere, keyframe_loc, keyframe_scale
from .stages_1_2 import PulseSpec


def animate_data_pulses(
    pulse_paths: List[PulseSpec],
    coll: bpy.types.Collection,
    bank,
    frame_end: int = 1080,
) -> None:
    """Create glowing spheres that travel smoothly along inter-stage rails."""
    for idx, (name, pts, color, f_start, f_end) in enumerate(pulse_paths):
        if len(pts) < 2:
            continue
        pmat = bank.emissive(f"Mat_Pulse_{idx}_{name}", color, strength=4.5)
        pulse = add_sphere(f"Pulse_{name}", pts[0], 0.09, pmat, coll, segments=12, rings=8)

        keyframe_scale(pulse, 1, (0.001, 0.001, 0.001))
        keyframe_scale(pulse, max(1, f_start - 2), (0.001, 0.001, 0.001))
        keyframe_scale(pulse, f_start, (1.0, 1.0, 1.0))
        keyframe_scale(pulse, min(frame_end, f_end), (1.0, 1.0, 1.0))
        keyframe_scale(pulse, min(frame_end, f_end + 3), (0.001, 0.001, 0.001))

        frames = np.linspace(f_start, f_end, len(pts))
        for f_val, pt in zip(frames, pts):
            keyframe_loc(pulse, int(round(f_val)), pt)


def animate_camera_tour(coll: bpy.types.Collection, frame_end: int = 1080) -> None:
    """Animate a tracked 34mm cinema camera across the 7 narrative beats."""
    target = bpy.data.objects.new("CamTarget", None)
    target.empty_display_type = "PLAIN_AXES"
    target.location = (3.5, 0.2, 2.2)
    coll.objects.link(target)

    cam_data = bpy.data.cameras.new("LJEPA_Camera")
    cam_data.lens = 34.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 250.0
    cam_obj = bpy.data.objects.new("LJEPA_Camera", cam_data)
    cam_obj.location = (-3.0, -24.5, 11.2)
    coll.objects.link(cam_obj)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    bpy.context.scene.camera = cam_obj

    # (frame, cam_loc, target_loc)
    beats = [
        (1, (1.8, -39.5, 14.2), (2.8, 0.4, 2.3)),
        (105, (3.2, -39.5, 13.8), (2.8, 0.4, 2.3)),
        (145, (-13.0, -12.6, 4.8), (-12.8, 0.0, 2.2)),
        (255, (-12.0, -12.0, 4.2), (-11.8, 0.0, 2.1)),
        (295, (-5.0, -11.2, 4.8), (-3.5, 0.8, 2.3)),
        (430, (0.0, -9.8, 4.1), (-0.4, 0.5, 2.2)),
        (465, (4.4, -10.6, 4.2), (5.0, 0.2, 2.3)),
        (630, (8.2, -9.2, 3.8), (8.4, 0.0, 2.3)),
        (665, (13.3, -10.2, 4.2), (13.3, -0.4, 1.8)),
        (860, (13.3, -9.8, 3.8), (13.3, -0.4, 1.6)),
        (890, (19.0, -9.8, 3.8), (19.0, -0.1, 2.2)),
        (985, (20.6, -9.2, 3.4), (20.6, -0.1, 2.3)),
        (1030, (2.8, -39.8, 14.0), (2.8, 0.4, 2.3)),
        (frame_end, (2.8, -39.8, 14.0), (2.8, 0.4, 2.3)),
    ]

    for frame, c_loc, t_loc in beats:
        keyframe_loc(cam_obj, frame, c_loc)
        keyframe_loc(target, frame, t_loc)


def configure_ffmpeg_output(mp4_path: str) -> None:
    """Configure Blender 5.3 render output for 1080p H.264 MP4 video."""
    scene = bpy.context.scene
    scene.render.filepath = mp4_path
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.ffmpeg.audio_codec = "NONE"
