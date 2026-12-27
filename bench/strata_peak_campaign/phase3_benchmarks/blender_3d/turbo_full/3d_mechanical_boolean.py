import bpy
import bmesh
import math
import os
from mathutils import Vector

# ---------------------------------------------------------------------------
# 1. Scene setup: clear everything
# ---------------------------------------------------------------------------
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

# Remove orphan data
for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
    try:
        block.remove()
    except Exception:
        pass

# ---------------------------------------------------------------------------
# 2. Helper: build a bracket arm with bolt holes via Boolean DIFFERENCE
# ---------------------------------------------------------------------------
def make_bracket_arm(name, length, width, thickness, hole_positions):
    """
    Create a rectangular arm mesh, then cut bolt holes using a Boolean
    modifier (DIFFERENCE) against a set of cylinder cutters.
    Returns the arm object.
    """
    # Base mesh: a box
    mesh = bpy.data.meshes.new(name + "_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    # Create a box manually so we control topology
    bmesh.ops.create_cube(bm, size=1.0)
    # Scale to desired dimensions
    verts = bm.verts
    for v in verts:
        v.co.x *= length
        v.co.y *= width
        v.co.z *= thickness
    bm.to_mesh(mesh)
    bm.free()

    # Bevel the edges to soften the part (shape/bevel step)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    # Bevel all edges with a small offset and segments
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bevel(
        bm,
        geom=geom,
        offset=0.06,
        segments=3,
        affect='EDGES',
        profile=0.5,
        clamp_overlap=True,
    )
    bm.to_mesh(mesh)
    bm.free()

    # Shade smooth for a nicer look
    for poly in mesh.polygons:
        poly.use_smooth = True

    # --- Build bolt-hole cutters -------------------------------------------
    cutter_meshes = []
    for i, (hx, hy) in enumerate(hole_positions):
        # Cylinder cutter
        c_mesh = bpy.data.meshes.new(f"{name}_cutter_{i}")
        c_obj = bpy.data.objects.new(f"{name}_cutter_{i}", c_mesh)
        bpy.context.collection.objects.link(c_obj)

        bm = bmesh.new()
        # Cylinder: radius 0.12, depth 1.0 (tall enough to cut through)
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            segments=32,
            radius1=0.12,
            radius2=0.12,
            depth=1.0,
        )
        bm.to_mesh(c_mesh)
        bm.free()

        c_obj.location = (hx, hy, 0.0)
        cutter_meshes.append(c_obj)

    # Join cutters into one object for a single Boolean modifier
    if cutter_meshes:
        bpy.ops.object.select_all(action='DESELECT')
        for c in cutter_meshes:
            c.select_set(True)
        bpy.context.view_layer.objects.active = cutter_meshes[0]
        bpy.ops.object.join()
        cutter = bpy.context.view_layer.objects.active
        cutter.name = name + "_cutters"

        # --- Boolean modifier: DIFFERENCE -----------------------------------
        mod = obj.modifiers.new(name="BoltHoles", type='BOOLEAN')
        mod.operation = 'DIFFERENCE'
        mod.object = cutter
        mod.solver = 'EXACT'

        # Apply the modifier so the holes become real geometry
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)

        # Delete the cutter object
        bpy.data.objects.remove(cutter, do_unlink=True)

    return obj

# ---------------------------------------------------------------------------
# 3. Build the articulated bracket
# ---------------------------------------------------------------------------
# Two arms joined at a pivot (articulated joint)
arm_a = make_bracket_arm(
    "BracketArmA",
    length=2.4, width=0.6, thickness=0.25,
    hole_positions=[(-0.9, 0.0), (0.9, 0.0)],
)
arm_b = make_bracket_arm(
    "BracketArmB",
    length=1.6, width=0.6, thickness=0.25,
    hole_positions=[(-0.6, 0.0), (0.6, 0.0)],
)

# Position arm A flat on the ground
arm_a.location = (0.0, 0.0, 0.125)

# Position arm B as the articulated second link: rotate around a hinge
arm_b.location = (1.2, 0.0, 0.125)
arm_b.rotation_euler = (0.0, math.radians(35), 0.0)  # hinge angle

# Pivot pin connecting the two arms
pivot_mesh = bpy.data.meshes.new("Pivot_mesh")
pivot_obj = bpy.data.objects.new("PivotPin", pivot_mesh)
bpy.context.collection.objects.link(pivot_obj)

bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.18, radius2=0.18, depth=0.6)
bm.to_mesh(pivot_mesh)
bm.free()
pivot_obj.location = (1.2, 0.0, 0.125)
pivot_obj.rotation_euler = (math.radians(90), 0.0, 0.0)  # pin along Y

# ---------------------------------------------------------------------------
# 4. Metallic PBR material (Principled BSDF)
# ---------------------------------------------------------------------------
mat = bpy.data.materials.new(name="BracketMetal")
mat.use_nodes = True
nodes = mat.node_tree.nodes
links = mat.node_tree.links

# Clear default nodes
for n in list(nodes):
    nodes.remove(n)

bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
bsdf.location = (0, 0)

# Set PBR values — handle version differences in input names
def set_input(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value
    else:
        # Fallback for older/newer naming
        for inp in node.inputs:
            if inp.name.lower() == name.lower():
                inp.default_value = value
                return

set_input(bsdf, "Base Color", (0.65, 0.65, 0.68, 1.0))
set_input(bsdf, "Metallic", 0.9)
set_input(bsdf, "Roughness", 0.25)
# Blender 4.x uses "Specular IOR Level"; older uses "Specular"
set_input(bsdf, "Specular IOR Level", 0.5)
set_input(bsdf, "Specular", 0.5)

output = nodes.new(type='ShaderNodeOutputMaterial')
output.location = (300, 0)
links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])

# Assign material to all bracket parts
for obj in (arm_a, arm_b, pivot_obj):
    obj.data.materials.append(mat)

# ---------------------------------------------------------------------------
# 5. Lighting + Camera
# ---------------------------------------------------------------------------
# Key light (area)
key_data = bpy.data.lights.new(name="KeyLight", type='AREA')
key_data.energy = 800
key_data.size = 3.0
key_obj = bpy.data.objects.new("KeyLight", key_data)
key_obj.location = (3.0, -3.0, 4.0)
key_obj.rotation_euler = (math.radians(45), 0.0, math.radians(30))
bpy.context.collection.objects.link(key_obj)

# Fill light (point)
fill_data = bpy.data.lights.new(name="FillLight", type='POINT')
fill_data.energy = 300
fill_obj = bpy.data.objects.new("FillLight", fill_data)
fill_obj.location = (-2.0, 2.0, 2.0)
bpy.context.collection.objects.link(fill_obj)

# Rim light (spot)
rim_data = bpy.data.lights.new(name="RimLight", type='SPOT')
rim_data.energy = 500
rim_data.spot_size = math.radians(60)
rim_obj = bpy.data.objects.new("RimLight", rim_data)
rim_obj.location = (0.0, 4.0, 3.0)
rim_obj.rotation_euler = (math.radians(-60), 0.0, 0.0)
bpy.context.collection.objects.link(rim_obj)

# World background (soft gray)
world = bpy.data.worlds.new("World")
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.05, 0.05, 0.06, 1.0)
    bg.inputs[1].default_value = 0.3
bpy.context.scene.world = world

# Camera
cam_data = bpy.data.cameras.new(name="Camera")
cam_data.lens = 50
cam_obj = bpy.data.objects.new("Camera", cam_data)
cam_obj.location = (4.5, -4.5, 3.0)
# Point camera at the bracket center
target = Vector((0.6, 0.0, 0.3))
direction = target - cam_obj.location
rot_quat = direction.to_track_quat('-Z', 'Y')
cam_obj.rotation_euler = rot_quat.to_euler()
bpy.context.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj

# ---------------------------------------------------------------------------
# 6. Render settings and render to /tmp/bracket.png
# ---------------------------------------------------------------------------
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.resolution_x = 1200
scene.render.resolution_y = 900
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = "/tmp/bracket.png"

bpy.ops.render.render(write_still=True)

print("Rendered to /tmp/bracket.png")