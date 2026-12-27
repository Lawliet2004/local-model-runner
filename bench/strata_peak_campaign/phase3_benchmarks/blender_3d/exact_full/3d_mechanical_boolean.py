import bpy
import math
import os

# ---------------------------------------------------------------------------
# Clean scene
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)

scene = bpy.context.scene


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_principled(name, base_color, metallic=0.9, roughness=0.25):
    """Create a metallic PBR material using a Principled BSDF."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (300, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)

    # Blender 4.x renamed some inputs; set defensively.
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness

    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return mat


def add_bevel(obj, width=0.02, segments=2, angle_limit=math.radians(45)):
    """Add a Bevel modifier (edge shaping / subdivision of edges)."""
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = angle_limit
    mod.harden_normals = False
    return mod


def apply_modifiers(obj):
    """Apply all modifiers on an object (needs active object context)."""
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except RuntimeError as exc:
            print(f"Warning: could not apply modifier '{mod.name}': {exc}")


def shade_smooth(obj, angle=math.radians(40)):
    """Smooth shading with an angle limit so flat faces stay flat."""
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=angle)
    except AttributeError:
        # Blender < 4.1 fallback
        bpy.ops.object.shade_smooth()
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = angle


def add_cylinder(name, radius, depth, location, rotation=(0, 0, 0), verts=32):
    bpy.ops.mesh.primitive_cylinder_add(
        radius=radius, depth=depth, vertices=verts,
        location=location, rotation=rotation,
    )
    obj = bpy.context.active_object
    obj.name = name
    return obj


def add_cube(name, size, location, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
steel = make_principled("BracketSteel", (0.75, 0.76, 0.78, 1.0), 0.9, 0.25)
dark_steel = make_principled("JointSteel", (0.45, 0.47, 0.50, 1.0), 0.9, 0.25)
accent = make_principled("AccentMetal", (0.85, 0.55, 0.20, 1.0), 0.9, 0.25)


# ---------------------------------------------------------------------------
# Part 1: Base plate with bolt holes (Boolean DIFFERENCE)
# ---------------------------------------------------------------------------
base = add_cube("BasePlate", 1.0, (0, 0, 0.05), scale=(1.6, 1.0, 0.1))

# Cutter cylinders for the bolt holes (kept as hidden Boolean operands).
hole_positions = [(-0.55, -0.3), (-0.55, 0.3), (0.55, -0.3), (0.55, 0.3)]
cutters = []
for i, (x, y) in enumerate(hole_positions):
    cyl = add_cylinder(f"HoleCutter_{i}", 0.09, 0.6, (x, y, 0.05), verts=24)
    cyl.hide_render = True
    cyl.hide_set(True)
    cutters.append(cyl)

# Boolean DIFFERENCE modifiers to cut the bolt holes.
for i, cyl in enumerate(cutters):
    mod = base.modifiers.new(name=f"BoltHole_{i}", type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cyl
    mod.solver = "EXACT"

# Shape/round the plate edges.
add_bevel(base, width=0.02, segments=3)

apply_modifiers(base)
base.data.materials.append(steel)
shade_smooth(base)


# ---------------------------------------------------------------------------
# Part 2: Upright post (the "articulated" arm base)
# ---------------------------------------------------------------------------
post = add_cube("Post", 1.0, (0, 0, 0.6), scale=(0.35, 0.35, 1.0))

# Lightening slot cut through the post (second Boolean DIFFERENCE).
slot = add_cube("SlotCutter", 1.0, (0, 0, 0.6), scale=(0.6, 0.2, 0.5))
slot.hide_render = True
slot.hide_set(True)
mod = post.modifiers.new(name="SlotCut", type="BOOLEAN")
mod.operation = "DIFFERENCE"
mod.object = slot
mod.solver = "EXACT"

add_bevel(post, width=0.02, segments=3)
apply_modifiers(post)
post.data.materials.append(steel)
shade_smooth(post)


# ---------------------------------------------------------------------------
# Part 3: Articulated arm (rotated about a pivot pin)
# ---------------------------------------------------------------------------
# Pivot pin along Y at the top of the post.
pin = add_cylinder("PivotPin", 0.12, 0.7, (0, 0, 1.1), rotation=(math.radians(90), 0, 0), verts=32)
add_bevel(pin, width=0.015, segments=2)
apply_modifiers(pin)
pin.data.materials.append(dark_steel)
shade_smooth(pin)

# The arm: a bar rotated 35 degrees about the pivot (articulation).
arm = add_cube("Arm", 1.0, (0, 0, 0), scale=(1.2, 0.25, 0.18))
arm.rotation_euler = (0, math.radians(-35), 0)

# Hole at the far end of the arm for a second bolt.
arm_hole = add_cylinder("ArmHoleCutter", 0.08, 0.6, (0, 0, 0), verts=24)
arm_hole.hide_render = True
arm_hole.hide_set(True)
mod = arm.modifiers.new(name="ArmHole", type="BOOLEAN")
mod.operation = "DIFFERENCE"
mod.object = arm_hole
mod.solver = "EXACT"

add_bevel(arm, width=0.02, segments=3)
apply_modifiers(arm)

# Position the arm so its inner end sits on the pivot pin.
arm.location = (0.55, 0, 1.1 + 0.55 * math.sin(math.radians(35)))
arm.data.materials.append(accent)
shade_smooth(arm)

# Pivot hub disc where arm meets post.
hub = add_cylinder("PivotHub", 0.2, 0.3, (0, 0, 1.1), rotation=(math.radians(90), 0, 0), verts=32)
add_bevel(hub, width=0.015, segments=2)
apply_modifiers(hub)
hub.data.materials.append(dark_steel)
shade_smooth(hub)


# ---------------------------------------------------------------------------
# Lighting
# ---------------------------------------------------------------------------
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.05, 0.06, 0.08, 1.0)
bg.inputs["Strength"].default_value = 1.0

# Key light
key_data = bpy.data.lights.new("Key", type="AREA")
key_data.energy = 800
key_data.size = 3.0
key_obj = bpy.data.objects.new("Key", key_data)
key_obj.location = (4, -4, 6)
key_obj.rotation_euler = (math.radians(45), 0, math.radians(45))
scene.collection.objects.link(key_obj)

# Fill light
fill_data = bpy.data.lights.new("Fill", type="AREA")
fill_data.energy = 300
fill_data.size = 4.0
fill_obj = bpy.data.objects.new("Fill", fill_data)
fill_obj.location = (-5, -2, 3)
fill_obj.rotation_euler = (math.radians(60), 0, math.radians(-60))
scene.collection.objects.link(fill_obj)

# Rim light
rim_data = bpy.data.lights.new("Rim", type="SPOT")
rim_data.energy = 500
rim_data.spot_size = math.radians(60)
rim_obj = bpy.data.objects.new("Rim", rim_data)
rim_obj.location = (0, 5, 4)
rim_obj.rotation_euler = (math.radians(-50), 0, 0)
scene.collection.objects.link(rim_obj)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
cam_data = bpy.data.cameras.new("Camera")
cam_data.lens = 50
cam_obj = bpy.data.objects.new("Camera", cam_data)
cam_obj.location = (4.5, -4.5, 3.2)

# Point the camera at the bracket center.
target = bpy.data.objects.new("CamTarget", None)
target.location = (0.2, 0, 0.8)
scene.collection.objects.link(target)

constraint = cam_obj.constraints.new(type="TRACK_TO")
constraint.target = target
constraint.track_axis = "TRACK_NEGATIVE_Z"
constraint.up_axis = "UP_Y"

scene.collection.objects.link(cam_obj)
scene.camera = cam_obj


# ---------------------------------------------------------------------------
# Render settings + render
# ---------------------------------------------------------------------------
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.resolution_x = 1280
scene.render.resolution_y = 960
scene.render.resolution_percentage = 100
scene.render.film_transparent = False

output_path = "/tmp/bracket.png"
scene.render.filepath = output_path
scene.render.image_settings.file_format = "PNG"

bpy.ops.render.render(write_still=True)
print(f"Rendered bracket to {output_path}")