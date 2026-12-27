"""
Studio Product Render — Smartwatch on a Curved Studio Backdrop
================================================================
Standalone Blender script. Creates:
  * A curved studio backdrop (cyc wall) built procedurally
  * A sleek smartwatch (case, glass screen, crown, band, lugs)
  * Glossy + matte PBR materials
  * 3-point Area lighting (key, fill, rim)
  * Camera framing with DOF
  * Cycles + EEVEE render settings and a rendered output

Run with:  blender --background --python studio_product_render.py
       or: paste into Blender's Scripting workspace and Run Script.
"""

import bpy
import math
from mathutils import Vector

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clear_scene():
    """Remove all objects and orphan data blocks."""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                  bpy.data.cameras, bpy.data.curves):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def new_mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def shade_smooth(obj, angle_deg=45.0):
    """Smooth shading; use auto-smooth if available (Blender < 4.1)."""
    for poly in obj.data.polygons:
        poly.use_smooth = True
    # Blender 4.1+ removed use_auto_smooth; guard for compatibility.
    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = math.radians(angle_deg)


def add_bevel(obj, width=0.02, segments=4):
    mod = obj.modifiers.new(name="Bevel", type='BEVEL')
    mod.width = width
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle_limit = math.radians(40)
    return mod


def assign_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

def make_pbr_material(name, base_color, metallic=0.0, roughness=0.5,
                      specular=0.5, emission=None, emission_strength=0.0,
                      coat=0.0, coat_roughness=0.03):
    """
    Create a Principled BSDF PBR material.
    Handles both Blender 3.x ('Specular Input') and 4.x ('Specular IOR Level').
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        return mat

    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness

    # Specular input name differs across versions
    for spec_name in ("Specular IOR Level", "Specular"):
        if spec_name in bsdf.inputs:
            bsdf.inputs[spec_name].default_value = specular
            break

    # Clearcoat (Blender 4.x) / Coat (3.x)
    for coat_name in ("Coat Weight", "Clearcoat"):
        if coat_name in bsdf.inputs:
            bsdf.inputs[coat_name].default_value = coat
            break
    for cr_name in ("Coat Roughness", "Clearcoat Roughness"):
        if cr_name in bsdf.inputs:
            bsdf.inputs[cr_name].default_value = coat_roughness
            break

    if emission is not None:
        for em_name in ("Emission Color", "Emission"):
            if em_name in bsdf.inputs:
                bsdf.inputs[em_name].default_value = (*emission, 1.0)
                break
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength

    return mat


# ---------------------------------------------------------------------------
# Curved Studio Backdrop (Cyc Wall)
# ---------------------------------------------------------------------------

def build_backdrop():
    """
    Build a seamless curved backdrop: flat floor sweeping up into a vertical
    wall. Profile is generated in the Y-Z plane and extruded along X.
    """
    # Profile: floor -> quarter-circle fillet -> vertical wall
    fillet_radius = 2.0
    floor_front = -8.0
    wall_top = 10.0
    half_width = 10.0

    profile = []
    # Flat floor
    profile.append((floor_front, 0.0))
    profile.append((0.0, 0.0))
    # Quarter-circle fillet (center at (0, fillet_radius))
    steps = 24
    for i in range(1, steps + 1):
        t = (math.pi / 2) * (i / steps)
        y = fillet_radius * math.sin(t)
        z = fillet_radius * (1 - math.cos(t))
        profile.append((y, z))
    # Vertical wall
    profile.append((fillet_radius, wall_top))

    verts = []
    faces = []
    n =