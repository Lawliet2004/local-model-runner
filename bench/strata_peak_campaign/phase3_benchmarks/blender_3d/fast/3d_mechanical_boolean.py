#!/usr/bin/env python3
"""
Standalone Blender script: builds an articulated mechanical bracket
(base plate + pivot pin + rotating arm + clamp jaw), cuts bolt holes with
a Boolean DIFFERENCE modifier, bevels the parts, assigns a metallic PBR
Principled BSDF, sets up lighting + camera, and renders to /tmp/bracket.png.

Run with:  blender --background --python bracket.py
or inside Blender's Python console / text editor.
"""

import math
import os

import bpy
from mathutils import Euler, Vector

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
OUTPUT_PATH = "/tmp/bracket.png"
RES_X, RES_Y = 1200, 900
RENDER_SAMPLES = 64

# ----------------------------------------------------------------------
# Scene helpers
# ----------------------------------------------------------------------
def clear_scene():
    """Remove every object and purge orphaned data-blocks."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials,
                 bpy.data.lights, bpy.data.cameras, bpy.data.curves):
        for item in list(coll):
            if item.users == 0:
                coll.remove(item)


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def activate(obj):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def apply_modifiers(obj):
    """Apply all modifiers on an object (works without operator context)."""
    for mod in list(obj.modifiers):
        try:
            obj.modifier_apply(mod.name)          # Blender 2.9+
        except (AttributeError, RuntimeError):
            activate(obj)
            bpy.ops.object.modifier_apply(modifier=mod.name)


def shade_smooth(obj, angle=math.radians(45)):
    """Smooth shading with an auto-smooth angle (handles 4.x API changes)."""
    activate(obj)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=angle)
    except TypeError:
        bpy.ops.object.shade_smooth()
        try:
            obj.data.use_auto_smooth = True
            obj.data.auto_smooth_angle = angle
        except AttributeError:
            pass


# ----------------------------------------------------------------------
# Primitive builders
# ----------------------------------------------------------------------
def make_box(name, size, location=(0, 0, 0), rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.rotation_euler = Euler(rotation)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return obj


def make_cylinder(name, radius, depth, location=(0, 0, 0),
                  rotation=(0, 0, 0), vertices=48):
    bpy.ops.mesh.primitive_cylinder_add(
        radius=radius, depth=depth, vertices=vertices, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = Euler(rotation)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return obj


# ----------------------------------------------------------------------
# Modifiers
# ----------------------------------------------------------------------
def add_bevel(obj, width=0.06, segments=3, angle=math.radians(30)):
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle_limit = angle
    mod.harden_normals = False
    return mod


def add_subsurf(obj, levels=1):
    mod = obj.modifiers.new(name="Subdivision", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    return mod


def boolean_difference(target, cutter):
    """Add a DIFFERENCE Boolean modifier and apply it."""
    mod = target.modifiers.new(name="BoltHoles", type="BOOLEAN")
    mod.operation = 'DIFFERENCE'
    mod.object = cutter
    try:
        mod.solver = 'EXACT'
    except TypeError:
        pass
    apply_modifiers(target)
    bpy.data.objects.remove(cutter, do_unlink=True)
    return mod


# ----------------------------------------------------------------------
# Material
# ----------------------------------------------------------------------
def make_metal_material(name="BracketMetal",
                        base_color=(0.62, 0.64, 0.67, 1.0),
                        metallic=0.9, roughness=0.25):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        out = mat.node_tree.nodes.get("Material Output")
        mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    # Optional inputs that differ between Blender versions - set defensively
    for key, value in (("Specular", 0.5), ("Specular IOR Level", 0.5),
                       ("IOR", 2.5), ("Anisotropic", 0.0)):
        if key in bsdf.inputs:
            bs