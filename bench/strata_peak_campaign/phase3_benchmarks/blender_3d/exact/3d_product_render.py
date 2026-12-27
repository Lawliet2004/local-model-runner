"""
Studio Product Render — Smartwatch on Curved Backdrop
Standalone Blender script (Blender 3.x / 4.x compatible).

Run with:  blender --background --python studio_product_render.py
Or open in Blender's Scripting workspace and Run Script.

Features:
  - Procedural curved studio backdrop (cyc) built with bmesh
  - Smartwatch model: case, glass screen, crown, button, matte silicone band
  - 3-point Area lighting (key, fill, rim) with soft shadows
  - Glossy + matte PBR materials (Principled BSDF)
  - Cycles render settings with EEVEE fallback
  - Camera framing with DOF and proper composition
"""

import bpy
import bmesh
import math
from mathutils import Vector, Matrix

# ---------------------------------------------------------------------------
# Scene cleanup
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                  bpy.data.cameras, bpy.data.curves, bpy.data.worlds):
        if block:
            try:
                block.remove()
            except TypeError:
                pass  # some blocks may be user-mapped / not removable


# ---------------------------------------------------------------------------
# Curved studio backdrop (cyc)
# ---------------------------------------------------------------------------
def build_backdrop(width=6.0, depth=6.0, height=4.0, fillet_radius=1.5,
                   segments=24):
    """
    Builds a seamless curved backdrop: floor sweeps up into a vertical wall
    with a quarter-circle fillet. Extruded along X for the given width.
    """
    mesh = bpy.data.meshes.new("BackdropMesh")
    obj = bpy.data.objects.new("StudioBackdrop", mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()

    # Profile points in the YZ plane (Y = depth direction, Z = height)
    # Floor runs from -depth to fillet start; fillet arc; wall rises to height.
    fillet_start_y = depth * 0.5 - fillet_radius
    profile = []
    # floor section
    profile.append(Vector((-depth, 0.0)))
    profile.append(Vector((fillet_start_y, 0.0)))
    # quarter-circle fillet (center at fillet_start_y + radius, z = radius)
    cy, cz = fillet_start_y + fillet_radius, fillet_radius
    for i in range(1, segments + 1):
        a = math.pi * 0.5 * (i / segments)  # 0 -> 90 deg
        profile.append(Vector((cy + math.sin(a) * fillet_radius - fillet_radius * 0,
                              cz - math.cos(a) * fillet_radius + fillet_radius)))
        # parametrize: point = center + radius*(sin a, -cos a) ... simpler:
    # rebuild fillet points cleanly:
    profile = profile[:2]
    for i in range(1, segments + 1):
        a = (math.pi * 0.5) * (i / segments)
        y = fillet_start_y + math.sin(a) * fillet_radius
        z = fillet_radius - math.cos(a) * fillet_radius
        profile.append(Vector((y, z)))
    # vertical wall
    profile.append(Vector((fillet_start_y + fillet_radius, height)))

    # extrude along X: two rails at -width/2 and +width/2
    verts = []
    for x in (-width * 0.5, width * 0.5):
        row = [bm.verts.new((x, p.x, p.y)) for p in profile]
        verts.append(row)

    for i in range(len(profile) - 1):
        bm.faces.new((verts[0][i], verts[1][i], verts[1][i + 1], verts[0][i + 1]))

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    # smooth shading across the fillet
    for poly in mesh.polygons:
        poly.use_smooth = True

    mat = bpy.data.materials.new("BackdropMatte")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.92, 0.92, 0.93, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Metallic"].default_value = 0.0
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_material(name, base_color, metallic, roughness,
                  emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None:
        # Blender 3.x uses "Emission"; 4.x uses "Emission Color" + strength
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
            bsdf.inputs["Emission Strength