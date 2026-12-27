import bpy
import bmesh
import math
import os
from mathutils import Vector

# ---------------------------------------------------------------------------
# 0. Scene reset
# ---------------------------------------------------------------------------
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
              bpy.data.cameras, bpy.data.curves):
    for item in list(block):
        block.remove(item)

scene = bpy.context.scene

# ---------------------------------------------------------------------------
# 1. Build the L-shaped bracket profile with bmesh
#    Profile lies in the XZ plane, extruded along Y.
# ---------------------------------------------------------------------------
THICK = 0.15      # wall thickness
BASE_LEN = 2.0    # horizontal arm length
FLANGE_H = 1.2    # vertical arm height
WIDTH = 0.8       # extrusion depth (Y)

profile = [
    (0.0, 0.0),
    (BASE_LEN, 0.0),
    (BASE_LEN, THICK),
    (THICK, THICK),
    (THICK, FLANGE_H),
    (0.0, FLANGE_H),
]

mesh = bpy.data.meshes.new("BracketMesh")
bm = bmesh.new()

verts = [bm.verts.new(Vector((x, -WIDTH / 2, z))) for x, z in profile]
face = bm.faces.new(verts)

# Extrude along +Y
ret = bmesh.ops.extrude_face_region(bm, geom=[face])
extruded_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
bmesh.ops.translate(bm, verts=extruded_verts, vec=(0.0, WIDTH, 0.0))

bm.normal_update()
bm.to_mesh(mesh)
bm.free()

bracket = bpy.data.objects.new("Bracket", mesh)
scene.collection.objects.link(bracket)

# ---------------------------------------------------------------------------
# 2. Bolt-hole cutter objects (cylinders) + Boolean DIFFERENCE modifiers
# ---------------------------------------------------------------------------
def make_cylinder(name, radius, depth, location, rotation):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius,
                                         depth=depth, location=location,
                                         rotation=rotation)
    cutter = bpy.context.active_object
    cutter.name = name
    return cutter

# Two holes in the horizontal base plate (drilled along Z)
hole_base = make_cylinder("HoleBase", radius=0.12, depth=1.0,
                          location=(BASE_LEN * 0.65, 0.0, THICK / 2),
                          rotation=(0.0, 0.0, 0.0))

# Two holes in the vertical flange (drilled along X)
hole_flange = make_cylinder("HoleFlange", radius=0.12, depth=1.0,
                            location=(THICK / 2, 0.0, FLANGE_H * 0.6),
                            rotation=(0.0, math.pi / 2, 0.0))

for cutter in (hole_base, hole_flange):
    mod = bracket.modifiers.new(name=f"Bool_{cutter.name}", type='BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = cutter
    mod.solver = 'EXACT'
    cutter.hide_render = True
    cutter.hide_set(True)

# ---------------------------------------------------------------------------
# 3. Bevel modifier (edge chamfers) + weighted normals for clean shading
# ---------------------------------------------------------------------------
bevel = bracket.modifiers.new(name="Bevel", type='BEVEL')
bevel.width = 0.02
bevel.segments = 3
bevel.limit_method = 'ANGLE'
bevel.angle_limit = math.radians(30)

# Apply modifiers so the final mesh is real geometry
bpy.context.view_layer.objects.active = bracket
bracket.select_set(True)
for mod in list(bracket.modifiers):
    bpy.ops.object.modifier_apply(modifier=mod.name)

# Shade smooth with weighted normals (keeps hard edges crisp)
bpy.ops.object.shade_smooth()
try:
    bpy.ops.object.modifier_add(type='WEIGHTED_NORMALS')
    wn = bracket.modifiers[-1]
    wn.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=wn.name)
except Exception:
    pass  # Weighted Normals addon may be unavailable; smooth shading still fine

# ---------------------------------------------------------------------------
# 4. Metallic PBR material (Principled BSDF)
# ---------------------------------------------------------------------------
mat = bpy.data.materials.new("BrushedMetal")
mat.use_nodes = True
nodes = mat.node_tree.nodes
bsdf = nodes.get("Principled BSDF")

def set_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return
    raise KeyError(f"None of {names} found on node {node.name}")

set_input(bsdf, ["Base Color"], (0.75, 0.76, 0.78, 1.0))
set_input(bsdf, ["Metallic"], 0.9)
set_input(bsdf, ["Roughness"], 0.25)
# Blender 3.x used "Specular"; 4.x uses "Specular IOR Level"
set_input(bsdf, ["Specular IOR Level", "Specular"], 0.5)

bracket.data.materials.append(mat)

# ---------------------------------------------------------------------------
# 5. Lighting: key area light + rim/fill lights