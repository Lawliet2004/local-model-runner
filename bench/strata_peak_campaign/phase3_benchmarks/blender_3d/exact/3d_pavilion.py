#!/usr/bin/env python3
"""
Procedural classical pavilion built entirely with bpy.

- Raised plinth (stepped base + floor slab)
- 6 cylindrical columns arranged in a rectangle (3 per long side)
- Pitched (gable) roof built with bmesh
- Procedural PBR marble material (Principled BSDF + noise veining)
- Sun light + camera aimed at the pavilion
- Renders to /tmp/pavilion.png

Run with:  blender --background --python pavilion.py
      or:  python pavilion.py   (with the bpy module installed)
"""

import math
import os

import bpy
import bmesh
from mathutils import Vector

OUTPUT_PATH = "/tmp/pavilion.png"

# --------------------------------------------------------------------------
# Scene helpers
# --------------------------------------------------------------------------


def clear_scene():
    """Remove every object / orphan datablock so the script is repeatable."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.curves, bpy.data.node_groups):
        for block in list(coll):
            try:
                coll.remove(block)
            except (RuntimeError, TypeError):
                pass

    # Wipe world node tree back to a clean state.
    world = bpy.data.worlds.new("PavilionWorld")
    bpy.data.worlds.active = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.035, 0.045, 0.07, 1.0)
        bg.inputs["Roughness"].default_value = 1.0


def link(obj):
    """Link an object into the active scene collection (2.8+ API)."""
    coll = bpy.context.scene.collection
    try:
        coll.objects.link(obj)
    except AttributeError:  # very old versions
        bpy.context.scene.link(obj)
    return obj


def set_active(obj):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def shade_smooth(obj, angle=45.0):
    """Smooth-shade with an auto-smooth angle guard for 2.8x / 3.x / 4.x."""
    set_active(obj)
    bpy.ops.object.shade_smooth()
    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = math.radians(angle)
    elif hasattr(obj.data, "polygons"):
        # Blender 4.1+ removed use_auto_smooth; add a Smooth by Angle modifier.
        mod = obj.modifiers.new("Smooth by Angle", 'SMOOTH_BY_ANGLE')
        if hasattr(mod, "angle"):
            mod.angle = math.radians(angle)


# --------------------------------------------------------------------------
# Marble material (procedural PBR)
# --------------------------------------------------------------------------


def _set_input(node, name, value):
    """Set a Principled input if it exists (handles 3.x vs 4.x renames)."""
    if name in node.inputs:
        node.inputs[name].default_value = value


def make_marble_material():
    """White Carrara-style marble: veining via Noise/Voronoi, low roughness."""
    mat = bpy.data.materials.new("Marble_PBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (600, 0)
    _set_input(bsdf, "Base Color", (0.9, 0.9, 0.9, 1.0))
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.18)
    _set_input(bsdf, "IOR", 1.55)
    # Blender 4.x renames
    _set_input(bsdf, "Specular IOR Level", 0.5)
    _set_input(bsdf, "Specular", 0.5)
    _set_input(bsdf, "Subsurface Weight", 0.0)
    _set_input(bsdf, "Subsurface", 0.0)
    _set_input(bsdf, "Transmission Weight", 0.0)
    _set_input(bsdf, "Transmission", 0.0)
    _set_input(bsdf, "Clearcoat", 0.25)
    _set_input(bsdf, "Clearcoat Roughness", 0.1)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex = nt.nodes.new("ShaderNodeTexCoord")
    tex.location = (-900, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
    nt.links.new(tex.outputs["Object"], mapping.inputs["Vector"])

    # Large-scale cloudiness (marble body colour variation)
    noise_big = nt.nodes.new("ShaderNodeTexNoise")
    noise_big.location = (-500, 200)
    noise_big.inputs["Scale"].default_value = 2