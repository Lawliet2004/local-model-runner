"""
Procedural classical pavilion in Blender.

Builds:
  * a raised two-tier plinth floor
  * 6 cylindrical columns arranged in a rectangle (3 x 2)
  * an entablature (architrave) band
  * a pitched (gable) roof
  * a procedural PBR marble material (Principled BSDF) on the structure
  * a Sun light and a Camera aimed at the pavilion
  * renders the result to /tmp/pavilion.png

Run with:  blender --background --python pavilion.py
       or: python pavilion.py   (with the bpy module installed)
"""

import math
import os

import bpy
from mathutils import Vector

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
OUTPUT_PATH = "/tmp/pavilion.png"

PLINTH_W = 9.0          # X extent
PLINTH_D = 7.0          # Y extent
PLINTH_STEP_H = 0.30    # height of each plinth tier

COL_RADIUS = 0.32
COL_HEIGHT = 3.4
COL_X = (-3.4, 0.0, 3.4)   # 3 columns along X
COL_Y = (-2.4, 2.4)        # 2 columns along Y  -> 6 columns total

ENTAB_H = 0.45
ROOF_OVERHANG = 0.7
ROOF_RISE = 1.6

RES_X, RES_Y = 1280, 720
SAMPLES = 128


# ----------------------------------------------------------------------
# Scene helpers
# ----------------------------------------------------------------------
def wipe_scene():
    """Remove every object and every datablock from the current file."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.curves, bpy.data.node_groups):
        for block in list(coll):
            try:
                coll.remove(block)
            except (RuntimeError, TypeError):
                pass


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def set_input(node, names, value):
    """Set a node input by trying several possible names (Blender versions)."""
    if isinstance(names, str):
        names = (names,)
    for name in names:
        if name in node.inputs:
            node.inputs[name].default_value = value
            return True
    return False


def assign(obj, material):
    obj.data.materials.clear()
    obj.data.materials.append(material)


def shade_smooth(obj, angle=math.radians(40.0)):
    """Smooth shading with an angle limit (works on 2.x and 4.x)."""
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = angle
    else:  # Blender 4.1+
        try:
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.shade_smooth_by_angle(angle=angle)
        except Exception:
            pass


# ----------------------------------------------------------------------
# Procedural PBR marble material
# ----------------------------------------------------------------------
def make_marble_material():
    mat = bpy.data.materials.new(name="Marble_PBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (600, 0)

    # --- coordinates -------------------------------------------------
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-900, 0)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)

    # --- base colour: veined marble -----------------------------------
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-500, 150)
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.6
    set_input(noise, "Distortion", 1.4)

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-300, 150)
    ramp.color_ramp.interpolation = 'B_SPLINE'
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.86, 0.85, 0.82, 1.0)   # warm white
    ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[1].color = (0.30, 0.31, 0.34, 1.0)   # grey veins
    e = ramp.color_ramp.elements.new(0.50)
    e.color = (0.62, 0.62, 0.64, 1.0)

    # fine grain speckle mixed into the base