"""
Studio product render: sleek smartwatch on a curved studio backdrop (cyclorama).
- Procedural curved backdrop mesh
- 3-point Area lighting (key / fill / rim)
- Glossy + matte PBR materials (Principled BSDF)
- Cycles & EEVEE render settings
- Camera framing with DOF
Standalone script - run inside Blender (Blender Python console or `blender --python this_file.py`).
Tested against Blender 3.x / 4.x API.
"""

import bpy
import bmesh
import math
from mathutils import Vector

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                  bpy.data.cameras, bpy.data.curves):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def set_active(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def shade_smooth(obj, angle_deg=45.0):
    """Smooth shading; Blender 4.1+ uses 'shade_smooth_by_angle', older uses auto_smooth."""
    set_active(obj)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=angle_deg)
    except (AttributeError, TypeError):
        bpy.ops.object.shade_smooth()
        try:
            obj.data.use_auto_smooth = True
            obj.data.auto_smooth_angle = math.radians(angle_deg)
        except AttributeError:
            pass


def add_bevel(obj, width=0.004, segments=4):
    mod = obj.modifiers.new("Bevel", 'BEVEL')
    mod.width = width
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle_limit = math.radians(40)
    return mod


def make_principled(name, base_color, metallic=0.0, roughness=0.5,
                    coat=0.0, coat_roughness=0.5, specular=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    # Blender 4.x input names differ slightly; guard with try/except
    for key, val in (("Coat Weight", coat), ("Clearcoat", coat),
                     ("Sheen", 0.0)):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = val
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = specular
    return mat


# ----------------------------------------------------------------------------
# Curved studio backdrop (cyclorama)
# ----------------------------------------------------------------------------

def build_cyclorama(width=4.0, floor_depth=3.0, fillet_radius=1.2,
                     wall_height=2.5, arc_segments=16):
    """
    Profile in the Y-Z plane:
      floor:  y from -floor_depth to 0 at z = 0
      fillet: quarter-circle arc, center (y=0, z=R), from (0,0) to (R,R)
      wall:   vertical from (R,R) up to (R, R+wall_height)
    Extruded along X by `width`.
    """
    R = fillet_radius
    profile = []
    # floor points (flat)
    profile.append(Vector((0.0, -floor_depth, 0.0)))
    profile.append(Vector((0.0, 0.0, 0.0)))
    # fillet arc
    for i in range(1, arc_segments + 1):
        a = math.radians(90.0 * i / arc_segments)  # 90deg -> 0deg
        y = R * math.sin(a)
        z = R * (1.0 - math.cos(a))
        profile.append(Vector((0.0, y, z)))
    # wall points
    wall_base = profile[-1].copy()
    for i in range(1, 5):
        profile.append(Vector((0.0, wall_base.y, wall_base.z + wall_height * i / 4.0)))

    mesh = bpy.data.meshes.new("Cyclorama")
    bm = bmesh.new()
    verts_l = [bm.verts.new((-width / 2.0, p.y, p.z)) for p in profile]
    verts_r = [bm.verts.new((width / 2.0, p.y, p.z)) for p in profile]
    for i in range(len(profile) - 1):
        bm.faces.new((verts_l[i], verts_r[i], verts_r[i + 1], verts_l[i + 1]))
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("StudioBackdrop", mesh)
    bpy.context.collection.objects.link(obj)
    shade_smooth(obj, angle_deg=60.0)
    return obj


# ----------------------------------------------------------------------------
#