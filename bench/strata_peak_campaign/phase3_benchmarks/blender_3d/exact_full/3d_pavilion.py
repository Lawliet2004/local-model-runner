"""
Procedural classical pavilion built entirely with Blender's Python API (bpy).

Creates:
  * a raised plinth (stylobate) floor
  * 6 cylindrical columns arranged in a rectangle (3 x 2 grid)
  * a pitched (gable) roof
  * a procedural PBR marble material (Principled BSDF + noise veining)
  * a Sun light
  * a Camera aimed at the pavilion
  * renders the scene to /tmp/pavilion.png

Run with:  blender --background --python pavilion.py
       or: python pavilion.py   (with the bpy module installed)
"""

import os
import math

import bpy
from mathutils import Vector

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
OUTPUT_PATH = "/tmp/pavilion.png"

PLINTH_W = 8.0          # X extent
PLINTH_D = 4.0          # Y extent
PLINTH_H = 0.6          # thickness
PLINTH_Z = 0.0          # bottom of plinth

COL_RADIUS = 0.35
COL_HEIGHT = 3.2
COL_COUNT_X = 3         # columns along X
COL_COUNT_Y = 2         # columns along Y (rows)

ROOF_OVERHANG = 0.6
ROOF_THICK = 0.25
ROOF_PITCH = 0.55       # rise / half-span

RES_X = 1280
RES_Y = 720
SAMPLES = 64


# ----------------------------------------------------------------------
# Scene helpers
# ----------------------------------------------------------------------
def wipe_scene():
    """Remove every object and datablock so the script is repeatable."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.curves, bpy.data.node_groups):
        for block in list(coll):
            try:
                coll.remove(block)
            except (RuntimeError, TypeError):
                pass


def set_input(node, names, value):
    """Set a Principled BSDF input, tolerating version-specific names."""
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def link(obj, material):
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return obj


# ----------------------------------------------------------------------
# Procedural marble material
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
    set_input(bsdf, ("Base Color",), (0.9, 0.9, 0.88, 1.0))
    set_input(bsdf, ("Roughness",), 0.25)
    set_input(bsdf, ("Metallic",), 0.0)
    set_input(bsdf, ("Specular", "Specular IOR Level"), 0.5)
    set_input(bsdf, ("IOR",), 1.55)
    set_input(bsdf, ("Subsurface", "Subsurface Color"), (0.0, 0.0, 0.0, 1.0))
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # --- veining: stretched noise -> color ramp -------------------------
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-900, 0)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 3.0)  # stretch veins

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-500, 0)
    noise.inputs["Scale"].default_value = 4.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.6

    # distort the noise with a second noise for organic veining
    warp = nt.nodes.new("ShaderNodeTexNoise")
    warp.location = (-500, -250)
    warp.inputs["Scale"].default_value = 1.5
    warp.inputs["Detail"].default_value = 4.0

    mix_vec = nt.nodes.new("ShaderNodeVectorMath")
    mix_vec.location = (-300, -100)
    mix_vec.operation = "ADD"

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-100, 0)
    ramp.color_ramp.interpolation = "B_SPLINE"
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.86, 0.85, 0.82, 1.0)   # base marble
    ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[1].color = (0.30, 0.31, 0.34, 1.0)   # grey veins
    mid = ramp.color_ramp.elements.new(0.50)
    mid.color = (0.72, 0.70, 0.66, 1.0)

    # --- roughness variation -------------------------------------------
    rough_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rough_ramp.location = (-100, -350)
    rough_ramp.color_ramp.elements[0].color = (0.12, 0.12, 0.12, 1.0)
    rough_ramp.color_ramp.elements[1].color = (0.45, 0.45, 0.45, 1.0)

    # --- subtle bump ----------------------------------------------------
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (300, -350)
    bump.inputs["Strength"].default_value = 0.15

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], warp.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix_vec.inputs[0])
    nt.links.new(warp.outputs["Fac"], mix_vec.inputs[1])
    nt.links.new(mix_vec.outputs["Vector"], ramp.inputs["Color"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(mix_vec.outputs["Fac"], rough_ramp.inputs["Color"])
    nt.links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(mix_vec.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


# ----------------------------------------------------------------------
# Geometry builders
# ----------------------------------------------------------------------
def make_box(name, size, location):
    """Axis-aligned box built from vertices (no operator context needed)."""
    sx, sy, sz = (s * 0.5 for s in size)
    verts = [
        (-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
        (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz),
    ]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5),
        (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0),
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_column(name, radius, height, location, segments=48):
    """Cylinder built procedurally with caps."""
    verts, faces = [], []
    half = height * 0.5

    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        x, y = radius * math.cos(a), radius * math.sin(a)
        verts.append((x, y, -half))
        verts.append((x, y, half))

    for i in range(segments):
        j = (i + 1) % segments
        faces.append((2 * i, 2 * j, 2 * j + 1, 2 * i + 1))

    faces.append(tuple(range(1, 2 * segments, 2)))          # bottom cap
    faces.append(tuple(range(0, 2 * segments, 2))[::-1])    # top cap

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_gable_roof(name, width, depth, thickness, pitch, base_z):
    """
    Pitched roof: a solid gable prism (rectangular base, ridge along X).
    Built directly from vertices so no edit-mode context is required.
    """
    hw, hd = width * 0.5, depth * 0.5
    rise = hd * pitch

    # 8 vertices: 4 eave corners, 2 ridge ends, plus thickness offset
    bottom = [
        (-hw, -hd, base_z), (hw, -hd, base_z),
        (hw, hd, base_z), (-hw, hd, base_z),
    ]
    top = [
        (-hw, -hd, base_z), (hw, -hd, base_z),
        (hw, hd, base_z), (-hw, hd, base_z),
    ]
    ridge = [
        (-hw, 0.0, base_z + rise), (hw, 0.0, base_z + rise),
    ]

    verts = []
    for (x, y, z) in bottom:
        verts.append((x, y, z))
    for (x, y, z) in top:
        verts.append((x, y, z + thickness))
    verts.append((ridge[0][0], ridge[0][1], ridge[0][2] + thickness))
    verts.append((ridge[1][0], ridge[1][1], ridge[1][2] + thickness))

    # indices
    b0, b1, b2, b3 = 0, 1, 2, 3
    t0, t1, t2, t3 = 4, 5, 6, 7
    r0, r1 = 8, 9

    faces = [
        # bottom slab
        (b0, b3, b2, b1),
        # left gable end (triangle)
        (b0, t0, r0), (b1, r1, t1),
        # right slope
        (b1, b2, t2, t1), (b3, r0, t0, b0),
        # left slope
        (b3, b0, t0, r0), (b2, b1, t1, r1),
        # top slopes
        (t1, t2, r1, r0), (t3, r0, r1, t2),
    ]

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ----------------------------------------------------------------------
# Build the pavilion
# ----------------------------------------------------------------------
def build_pavilion():
    marble = make_marble_material()
    objects = []

    # --- plinth -------------------------------------------------------
    plinth = make_box(
        "Plinth",
        (PLINTH_W, PLINTH_D, PLINTH_H),
        (0.0, 0.0, PLINTH_Z + PLINTH_H * 0.5),
    )
    objects.append(plinth)

    # --- columns (3 x 2 rectangle) -------------------------------------
    inset = 0.7
    span_x = PLINTH_W - 2 * inset
    span_y = PLINTH_D - 2 * inset
    col_z = PLINTH_Z + PLINTH_H + COL_HEIGHT * 0.5

    for ix in range(COL_COUNT_X):
        for iy in range(COL_COUNT_Y):
            x = -span_x * 0.5 + span_x * ix / (COL_COUNT_X - 1)
            y = -span_y * 0.5 + span_y * iy / (COL_COUNT_Y - 1)
            col = make_column(
                f"Column_{ix}_{iy}", COL_RADIUS, COL_HEIGHT, (x, y, col_z)
            )
            objects.append(col)

    # --- pitched roof --------------------------------------------------
    roof_base_z = PLINTH_Z + PLINTH_H + COL_HEIGHT
    roof = make_gable_roof(
        "Roof",
        PLINTH_W + 2 * ROOF_OVERHANG,
        PLINTH_D + 2 * ROOF_OVERHANG,
        ROOF_THICK,
        ROOF_PITCH,
        roof_base_z,
    )
    objects.append(roof)

    for obj in objects:
        link(obj, marble)

    return objects


# ----------------------------------------------------------------------
# Lighting, camera, render
# ----------------------------------------------------------------------
def add_sun(energy=4.0, elevation=45.0, azimuth=135.0):
    light = bpy.data.lights.new(name="Sun", type="SUN")
    light.energy = energy
    light.angle = math.radians(2.0)          # slightly soft shadows
    obj = bpy.data.objects.new("Sun", light)
    bpy.context.scene.collection.objects.link(obj)

    el, az = math.radians(elevation), math.radians(azimuth)
    # Sun points along -Z of its own frame; aim it toward the origin
    direction = Vector((
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ))
    obj.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    obj.location = direction * 12.0
    return obj


def add_camera(target=Vector((0.0, 0.0, 2.0)), distance=14.0, lens=50.0):
    cam_data = bpy.data.cameras.new(name="Camera")
    cam_data.lens = lens
    cam_data.clip_end = 500.0
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.scene.collection.objects.link(cam)

    # place camera up and to the side, then aim it at the pavilion
    pos = target + Vector((distance * 0.75, -distance * 0.65, distance * 0.45))
    cam.location = pos
    direction = (target - pos).normalized()
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    bpy.context.scene.camera = cam
    return cam


def setup_render():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = True
    scene.render.resolution_x = RES_X
    scene.render.resolution_y = RES_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = OUTPUT_PATH

    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg =