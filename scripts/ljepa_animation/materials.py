"""Studio environment, Blender 5.3 compositor bloom, materials, and animation helpers."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import bpy
from mathutils import Vector

# Palette constants (RGBA)
COL_BG = (0.015, 0.024, 0.052, 1.0)
COL_SLATE = (0.032, 0.048, 0.088, 1.0)
COL_BAY_EDGE = (0.09, 0.22, 0.42, 1.0)
COL_CYAN = (0.13, 0.83, 0.93, 1.0)      # #22D3EE
COL_TEAL = (0.08, 0.72, 0.65, 1.0)      # #14B8A6
COL_AMBER = (0.96, 0.62, 0.04, 1.0)     # #F59E0B
COL_VIOLET = (0.65, 0.55, 0.98, 1.0)    # #A78BFA
COL_CRIMSON = (0.96, 0.25, 0.37, 1.0)   # #F43F5E
COL_WHITE = (0.91, 0.94, 1.00, 1.0)     # #E8F0FE
COL_DIM = (0.28, 0.38, 0.52, 1.0)


def clear_scene() -> None:
    """Reset the active Blender scene and purge orphaned datablocks without unloading add-ons."""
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
        scene.world = bpy.data.worlds.new("StudioWorld")


def ensure_collection(name: str) -> bpy.types.Collection:
    """Create and link a top-level collection to the active scene."""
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


def setup_world_and_render(
    fps: int = 30,
    frame_start: int = 1,
    frame_end: int = 1080,
    width: int = 1920,
    height: int = 1080,
) -> None:
    """Configure Blender 5.3 EEVEE, AgX color management, and Compositor Bloom."""
    scene = bpy.context.scene
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    scene.frame_set(1)

    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 24
    scene.render.fps = fps
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0

    world = scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = COL_BG
        bg.inputs["Strength"].default_value = 1.0

    # Blender 5.3 compositor uses scene.compositing_node_group
    ng = bpy.data.node_groups.new("LJEPA_Compositor", "CompositorNodeTree")
    scene.compositing_node_group = ng
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    gl = ng.nodes.new("CompositorNodeGlare")
    co = ng.nodes.new("NodeGroupOutput")

    gl.inputs["Type"].default_value = "Bloom"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = 1.35
    gl.inputs["Strength"].default_value = 0.28
    gl.inputs["Size"].default_value = 0.65

    ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ng.links.new(gl.outputs["Image"], co.inputs["Image"])


class MaterialBank:
    """Factory for reusable dark-studio glass, slate, and emissive materials."""

    def __init__(self) -> None:
        self.floor = self.metal_slate("Mat_Floor", (0.018, 0.028, 0.056, 1.0), roughness=0.26, metallic=0.38)
        self.plinth = self.metal_slate("Mat_Plinth", (0.028, 0.045, 0.088, 1.0), roughness=0.32, metallic=0.42)
        self.bay_trim = self.emissive("Mat_BayTrim", COL_BAY_EDGE, strength=1.4)

        self.glass_cyan = self.glass("Mat_Glass_Cyan", COL_CYAN, alpha=0.20)
        self.glass_amber = self.glass("Mat_Glass_Amber", COL_AMBER, alpha=0.22)
        self.glass_violet = self.glass("Mat_Glass_Violet", COL_VIOLET, alpha=0.22)
        self.glass_teal = self.glass("Mat_Glass_Teal", COL_TEAL, alpha=0.22)
        self.glass_crimson = self.glass("Mat_Glass_Crimson", COL_CRIMSON, alpha=0.24)
        self.glass_dark = self.glass("Mat_Glass_Dark", (0.05, 0.09, 0.16, 1.0), alpha=0.45, roughness=0.30)

        self.cyan = self.emissive("Mat_Emissive_Cyan", COL_CYAN, strength=2.6)
        self.cyan_soft = self.emissive("Mat_Emissive_CyanSoft", (0.08, 0.42, 0.56, 1.0), strength=1.1)
        self.teal = self.emissive("Mat_Emissive_Teal", COL_TEAL, strength=2.6)
        self.amber = self.emissive("Mat_Emissive_Amber", COL_AMBER, strength=2.8)
        self.violet = self.emissive("Mat_Emissive_Violet", COL_VIOLET, strength=2.8)
        self.crimson = self.emissive("Mat_Emissive_Crimson", COL_CRIMSON, strength=3.4)
        self.dim = self.emissive("Mat_Emissive_Dim", COL_DIM, strength=0.65)
        self.wire_sphere = self.emissive("Mat_Wire_Sphere", (0.14, 0.56, 0.72, 1.0), strength=1.2)

        self.text_white = self.emissive("Mat_Text_White", COL_WHITE, strength=1.7)
        self.text_cyan = self.emissive("Mat_Text_Cyan", COL_CYAN, strength=1.7)
        self.text_amber = self.emissive("Mat_Text_Amber", COL_AMBER, strength=1.8)
        self.text_violet = self.emissive("Mat_Text_Violet", COL_VIOLET, strength=1.8)
        self.text_teal = self.emissive("Mat_Text_Teal", COL_TEAL, strength=1.8)
        self.text_crimson = self.emissive("Mat_Text_Crimson", COL_CRIMSON, strength=2.0)

    @staticmethod
    def metal_slate(name: str, color: Sequence[float], roughness: float = 0.30, metallic: float = 0.40) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Coat Weight"].default_value = 0.25
        return mat

    @staticmethod
    def glass(name: str, color: Sequence[float], alpha: float = 0.22, roughness: float = 0.14) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.surface_render_method = "BLENDED"
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = 0.05
        bsdf.inputs["Alpha"].default_value = alpha
        bsdf.inputs["Emission Color"].default_value = color
        bsdf.inputs["Emission Strength"].default_value = 0.22
        return mat

    @staticmethod
    def emissive(name: str, color: Sequence[float], strength: float = 2.5, alpha: float = 1.0) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        if alpha < 1.0:
            mat.surface_render_method = "BLENDED"
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.25
        bsdf.inputs["Alpha"].default_value = alpha
        bsdf.inputs["Emission Color"].default_value = color
        bsdf.inputs["Emission Strength"].default_value = strength
        return mat


def add_box(
    name: str,
    loc: Sequence[float],
    size: Sequence[float],
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    bevel: float = 0.03,
    rot: Sequence[float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size[0], size[1], size[2])
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = bevel
        bev.segments = 2
    obj.data.materials.append(mat)
    return _link(obj, coll)


def add_cylinder(
    name: str,
    loc: Sequence[float],
    radius: float,
    depth: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    rot: Sequence[float] = (0.0, 0.0, 0.0),
    vertices: int = 24,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return _link(obj, coll)


def add_sphere(
    name: str,
    loc: Sequence[float],
    radius: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    segments: int = 24,
    rings: int = 16,
    wireframe: bool = False,
    wire_thickness: float = 0.014,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    if wireframe:
        wf = obj.modifiers.new("Wire", "WIREFRAME")
        wf.thickness = wire_thickness
        wf.use_replace = True
    else:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    obj.data.materials.append(mat)
    return _link(obj, coll)


def add_curve_tube(
    name: str,
    points: Iterable[Sequence[float]],
    bevel_depth: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    cyclic: bool = False,
) -> bpy.types.Object:
    pts = list(points)
    curve_data = bpy.data.curves.new(name + "_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = bevel_depth
    curve_data.bevel_resolution = 3
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    for idx, p in enumerate(pts):
        spline.points[idx].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    spline.use_cyclic_u = cyclic
    obj = bpy.data.objects.new(name, curve_data)
    obj.data.materials.append(mat)
    return _link(obj, coll)


def add_label(
    name: str,
    text: str,
    loc: Sequence[float],
    size: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    rot: Sequence[float] = (math.radians(78), 0.0, 0.0),
    align_x: str = "CENTER",
    extrude: float = 0.012,
) -> bpy.types.Object:
    curve = bpy.data.curves.new(name + "_Text", type="FONT")
    curve.body = text
    curve.size = size
    curve.extrude = extrude
    curve.align_x = align_x
    curve.align_y = "CENTER"
    obj = bpy.data.objects.new(name, curve)
    obj.location = loc
    obj.rotation_euler = rot
    obj.data.materials.append(mat)
    return _link(obj, coll)


def keyframe_loc(obj: bpy.types.Object, frame: int, loc: Sequence[float]) -> None:
    obj.location = loc
    obj.keyframe_insert(data_path="location", frame=frame)


def keyframe_scale(obj: bpy.types.Object, frame: int, scale: Sequence[float]) -> None:
    obj.scale = scale
    obj.keyframe_insert(data_path="scale", frame=frame)


def keyframe_rot(obj: bpy.types.Object, frame: int, rot: Sequence[float]) -> None:
    obj.rotation_euler = rot
    obj.keyframe_insert(data_path="rotation_euler", frame=frame)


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
        c_sock = bsdf.inputs["Emission Color"]
        c_sock.default_value = color
        c_sock.keyframe_insert(data_path="default_value", frame=frame)
        b_sock = bsdf.inputs["Base Color"]
        b_sock.default_value = color
        b_sock.keyframe_insert(data_path="default_value", frame=frame)


def setup_studio_floor_and_lights(coll: bpy.types.Collection, bank: MaterialBank) -> None:
    """Create dark reflective optical-bench floor, stage bays, and 3-point lighting."""
    add_box("Studio_Floor", (4.0, 0.5, -0.15), (56.0, 24.0, 0.30), bank.floor, coll, bevel=0.0)

    bays = [
        ("Bay_Zone0", -12.3, 0.0, 8.0, 5.4),
        ("Bay_Stage1", -3.1, 0.7, 9.4, 7.2),
        ("Bay_Stage2", 6.2, 0.4, 8.0, 6.6),
        ("Bay_Stage34", 17.5, 0.2, 13.4, 7.4),
    ]
    for bname, bx, by, bw, bd in bays:
        add_box(bname, (bx, by, 0.04), (bw, bd, 0.08), bank.plinth, coll, bevel=0.02)
        hw, hd = bw * 0.5, bd * 0.5
        rim_pts = [
            (bx - hw, by - hd, 0.085),
            (bx + hw, by - hd, 0.085),
            (bx + hw, by + hd, 0.085),
            (bx - hw, by + hd, 0.085),
        ]
        add_curve_tube(bname + "_Rim", rim_pts, 0.015, bank.bay_trim, coll, cyclic=True)

    lights = [
        ("Light_Key", (4.0, -14.0, 12.0), (math.radians(52), 0.0, 0.0), 1800.0, 14.0, (0.88, 0.94, 1.0)),
        ("Light_Fill", (-14.0, -9.0, 8.0), (math.radians(60), 0.0, math.radians(-35)), 900.0, 12.0, (0.65, 0.88, 1.0)),
        ("Light_Rim", (14.0, 10.0, 10.0), (math.radians(-55), 0.0, math.radians(150)), 1400.0, 12.0, (0.55, 0.75, 1.0)),
    ]
    for lname, loc, rot, energy, size, col in lights:
        ldata = bpy.data.lights.new(lname, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = col
        lobj = bpy.data.objects.new(lname, ldata)
        lobj.location = loc
        lobj.rotation_euler = rot
        _link(lobj, coll)
