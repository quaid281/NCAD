"""Locked 2.5D orthographic studio canvas, palette, and keyframe helpers for Blender 5.3."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import bpy

COL_BG = (0.014, 0.022, 0.048, 1.0)
COL_CARD = (0.028, 0.046, 0.090, 1.0)
COL_BORDER = (0.10, 0.24, 0.44, 1.0)
COL_TILE_IDLE = (0.055, 0.095, 0.175, 1.0)
COL_CYAN = (0.13, 0.83, 0.93, 1.0)
COL_TEAL = (0.08, 0.72, 0.65, 1.0)
COL_AMBER = (0.96, 0.62, 0.04, 1.0)
COL_VIOLET = (0.65, 0.55, 0.98, 1.0)
COL_CRIMSON = (0.96, 0.25, 0.37, 1.0)
COL_WHITE = (0.92, 0.95, 1.00, 1.0)
COL_MUTED = (0.50, 0.62, 0.78, 1.0)


def clear_scene() -> None:
    """Clear active scene objects and datablocks without resetting Blender preferences."""
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for datablock in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.curves,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.node_groups,
        bpy.data.collections,
    ):
        for item in list(datablock):
            datablock.remove(item, do_unlink=True)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("OrthoWorld")


def ensure_collection(name: str) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    return coll


def _link(obj: bpy.types.Object, coll: bpy.types.Collection) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)
    return obj


def setup_ortho_scene(fps: int = 30, frame_end: int = 840) -> None:
    """Configure Blender 5.3 EEVEE, AgX, compositor bloom, and locked 16:9 orthographic camera."""
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = frame_end
    scene.frame_set(1)

    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 24
    scene.render.fps = fps
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0

    world = scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = COL_BG
        bg.inputs["Strength"].default_value = 1.0

    # Blender 5.3 compositor bloom
    ng = bpy.data.node_groups.new("TCN_Comp", "CompositorNodeTree")
    scene.compositing_node_group = ng
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    gl = ng.nodes.new("CompositorNodeGlare")
    co = ng.nodes.new("NodeGroupOutput")
    gl.inputs["Type"].default_value = "Bloom"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = 1.35
    gl.inputs["Strength"].default_value = 0.24
    gl.inputs["Size"].default_value = 0.60
    ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ng.links.new(gl.outputs["Image"], co.inputs["Image"])

    # Locked 2.5D orthographic camera: X in [-8.8, +8.8], Z in [-4.95, +4.95]
    cam_coll = ensure_collection("00_Camera_Lights")
    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 17.6
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("OrthoCam", cam_data)
    cam.location = (0.0, -20.0, 0.0)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    _link(cam, cam_coll)
    scene.camera = cam

    # Soft front studio fill light so 2.5D bevels catch subtle highlights
    ldata = bpy.data.lights.new("OrthoKey", type="AREA")
    ldata.energy = 1400.0
    ldata.size = 18.0
    ldata.color = (0.90, 0.95, 1.0)
    lobj = bpy.data.objects.new("OrthoKey", ldata)
    lobj.location = (-4.0, -16.0, 6.0)
    lobj.rotation_euler = (math.radians(70.0), 0.0, math.radians(-12.0))
    _link(lobj, cam_coll)


class OrthoPalette:
    """Reusable materials for 2.5D orthographic explainer cards, tiles, and text."""

    def __init__(self) -> None:
        self.bg_plane = self.matte("Mat_BG", COL_BG, roughness=0.85)
        self.card = self.matte("Mat_Card", COL_CARD, roughness=0.45, metallic=0.15)
        self.callout = self.matte("Mat_Callout", (0.018, 0.032, 0.068, 1.0), roughness=0.40, metallic=0.20)
        self.tile_idle = self.matte("Mat_TileIdle", COL_TILE_IDLE, roughness=0.35, metallic=0.20)
        self.border = self.emissive("Mat_Border", COL_BORDER, strength=1.15)
        self.axis_line = self.emissive("Mat_Axis", (0.20, 0.32, 0.48, 1.0), strength=0.9)

        self.cyan = self.emissive("Mat_Cyan", COL_CYAN, strength=2.0)
        self.teal = self.emissive("Mat_Teal", COL_TEAL, strength=2.0)
        self.amber = self.emissive("Mat_Amber", COL_AMBER, strength=2.2)
        self.violet = self.emissive("Mat_Violet", COL_VIOLET, strength=2.1)
        self.crimson = self.emissive("Mat_Crimson", COL_CRIMSON, strength=2.6)
        self.muted = self.emissive("Mat_Muted", COL_MUTED, strength=0.9)

        self.glass_cyan = self.glass("Mat_GlassCyan", COL_CYAN, alpha=0.20)
        self.glass_amber = self.glass("Mat_GlassAmber", COL_AMBER, alpha=0.22)
        self.glass_crimson = self.glass("Mat_GlassCrimson", COL_CRIMSON, alpha=0.22)

        self.text_white = self.emissive("Mat_TxtWhite", COL_WHITE, strength=1.55)
        self.text_muted = self.emissive("Mat_TxtMuted", (0.64, 0.75, 0.90, 1.0), strength=1.35)
        self.text_cyan = self.emissive("Mat_TxtCyan", COL_CYAN, strength=1.65)
        self.text_teal = self.emissive("Mat_TxtTeal", COL_TEAL, strength=1.65)
        self.text_amber = self.emissive("Mat_TxtAmber", COL_AMBER, strength=1.75)
        self.text_violet = self.emissive("Mat_TxtViolet", COL_VIOLET, strength=1.75)
        self.text_crimson = self.emissive("Mat_TxtCrimson", COL_CRIMSON, strength=1.90)

    @staticmethod
    def matte(name: str, color: Sequence[float], roughness: float = 0.5, metallic: float = 0.1) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        return mat

    @staticmethod
    def glass(name: str, color: Sequence[float], alpha: float = 0.20) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.surface_render_method = "BLENDED"
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.18
        bsdf.inputs["Alpha"].default_value = alpha
        bsdf.inputs["Emission Color"].default_value = color
        bsdf.inputs["Emission Strength"].default_value = 0.35
        return mat

    @staticmethod
    def emissive(name: str, color: Sequence[float], strength: float = 1.8) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.28
        bsdf.inputs["Emission Color"].default_value = color
        bsdf.inputs["Emission Strength"].default_value = strength
        return mat


def add_box_2d(
    name: str,
    x: float,
    z: float,
    w: float,
    h: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    y: float = 0.0,
    depth: float = 0.06,
    bevel: float = 0.015,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, z))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (w, depth, h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = bevel
        bev.segments = 2
    obj.data.materials.append(mat)
    return _link(obj, coll)


def add_card(
    name: str,
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    pal: OrthoPalette,
    coll: bpy.types.Collection,
    border_mat: bpy.types.Material | None = None,
    y: float = 0.16,
) -> bpy.types.Object:
    cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    w, h = x1 - x0, z1 - z0
    card = add_box_2d(name, cx, cz, w, h, pal.card, coll, y=y, depth=0.05, bevel=0.02)
    pts = [(x0, y - 0.03, z0), (x1, y - 0.03, z0), (x1, y - 0.03, z1), (x0, y - 0.03, z1)]
    add_line(name + "_Rim", pts, 0.013, border_mat or pal.border, coll, cyclic=True)
    return card


def add_line(
    name: str,
    points: Iterable[Sequence[float]],
    thickness: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    cyclic: bool = False,
) -> bpy.types.Object:
    pts = list(points)
    curve = bpy.data.curves.new(name + "_Curve", type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = thickness
    curve.bevel_resolution = 2
    spline = curve.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        spline.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    spline.use_cyclic_u = cyclic
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    return _link(obj, coll)


def add_text(
    name: str,
    body: str,
    x: float,
    z: float,
    size: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    y: float = -0.06,
    align_x: str = "CENTER",
    align_y: str = "CENTER",
) -> bpy.types.Object:
    curve = bpy.data.curves.new(name + "_Txt", type="FONT")
    curve.body = body
    curve.size = size
    curve.extrude = 0.006
    curve.align_x = align_x
    curve.align_y = align_y
    obj = bpy.data.objects.new(name, curve)
    obj.location = (x, y, z)
    obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    obj.data.materials.append(mat)
    return _link(obj, coll)


def set_visible_window(obj: bpy.types.Object, f_on: int, f_off: int, frame_end: int = 840) -> None:
    """Toggle object visibility cleanly over [f_on, f_off) without leftover overlaps."""
    for f, hidden in ((1, True), (max(1, f_on - 1), True), (f_on, False), (min(frame_end, f_off), True)):
        obj.hide_viewport = hidden
        obj.hide_render = hidden
        obj.keyframe_insert(data_path="hide_viewport", frame=f)
        obj.keyframe_insert(data_path="hide_render", frame=f)


def keyframe_loc(obj: bpy.types.Object, frame: int, loc: Sequence[float]) -> None:
    obj.location = loc
    obj.keyframe_insert(data_path="location", frame=frame)


def keyframe_scale(obj: bpy.types.Object, frame: int, scale: Sequence[float]) -> None:
    obj.scale = scale
    obj.keyframe_insert(data_path="scale", frame=frame)


def keyframe_emission(
    mat: bpy.types.Material,
    frame: int,
    strength: float,
    color: Sequence[float] | None = None,
) -> None:
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    s_sock = bsdf.inputs["Emission Strength"]
    s_sock.default_value = strength
    s_sock.keyframe_insert(data_path="default_value", frame=frame)
    if color is not None:
        for sock_name in ("Emission Color", "Base Color"):
            sock = bsdf.inputs[sock_name]
            sock.default_value = color
            sock.keyframe_insert(data_path="default_value", frame=frame)


def configure_mp4_output(mp4_path: str) -> None:
    """Configure Blender 5.3 video output (media_type='VIDEO' before file_format='FFMPEG')."""
    scene = bpy.context.scene
    scene.render.filepath = mp4_path
    scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.ffmpeg.audio_codec = "NONE"
