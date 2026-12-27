"""
Standalone Blender script: builds an articulated mechanical bracket with
Boolean-cut bolt holes, beveled edges, a metallic PBR material, lighting,
a camera, and renders the result to /tmp/bracket.png.

Run with:  blender --background --python bracket.py
       or: python3 bracket.py   (Blender module available)
"""

import bpy
import math
import os
from mathutils import Vector, Euler

# ----------------------------------------------------------------------
# Scene reset
# ----------------------------------------------------------------------
def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                  bpy.data.cameras, bpy.data.curves):
        for item in list(block):
            block.remove(item)


# ----------------------------------------------------------------------
# Material helpers
# ----------------------------------------------------------------------
def make_metal_material(name="BrushedSteel", color=(0.75, 0.78, 0.80, 1.0),
                        metallic=0.9, roughness=0.25):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    # Clear default nodes except the Principled BSDF + output
    for node in list(nodes):
        if node.type not in {'BSDF_PRINCIPLED', 'OUTPUT_MATERIAL'}:
            nodes.remove(node)

    bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        bsdf = nodes.new('ShaderNodeBsdfPrincipled')
    out = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL'), None)
    if out is None:
        out = nodes.new('ShaderNodeOutputMaterial')

    # Principled BSDF inputs (Blender 2.8+ naming)
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Roughness'].default_value = roughness
    # Some versions expose 'Specular' / 'IOR'; keep defaults sane
    if 'Specular' in bsdf.inputs:
        bsdf.inputs['Specular'].default_value = 0.6
    if 'IOR' in bsdf.inputs:
        bsdf.inputs['IOR'].default_value = 1.45

    mat.node_tree.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def assign(obj, mat):
    if obj.data and hasattr(obj.data, 'materials'):
        obj.data.materials.clear()
        obj.data.materials.append(mat)


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def add_cube(name, size=(1, 1, 1), location=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


def add_cylinder(name, radius=0.1, depth=0.4, location=(0, 0, 0),
                 rotation=(0, 0, 0), verts=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius,
                                         depth=depth, location=location,
                                         rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def boolean_difference(target, cutter):
    """Add a DIFFERENCE Boolean modifier and apply it."""
    mod = target.modifiers.new(name=f"bool_{cutter.name}", type='BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = cutter
    mod.solver = 'EXACT'
    # Apply the modifier so the hole is real geometry
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)


def bevel(obj, amount=0.02, segments=3):
    mod = obj.modifiers.new(name="Bevel", type='BEVEL')
    mod.width = amount
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle_limit = math.radians(40)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def shade_smooth(obj):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.shade_smooth()


# ----------------------------------------------------------------------
# Build the bracket
# ----------------------------------------------------------------------
def build_bracket():
    steel = make_metal_material("BrushedSteel")
    dark  = make_metal_material("DarkSteel", color=(0.35, 0.36, 0.38, 1.0),
                                metallic=0.9, roughness=0.35)

    # --- Base plate -------------------------------------------------
    base = add_cube("BasePlate", size=(2.4, 1.2, 0.16), location=(0, 0, 0.08))
    # Four bolt holes near the corners
    hole_positions = [(-0.9, -0.4), (-0.9, 0.4), (0.9, -0.4), (0.9, 0.4)]
    for i, (x, y) in enumerate(hole_positions):
        cutter = add_cylinder(f"HoleBase_{i}", radius=0.