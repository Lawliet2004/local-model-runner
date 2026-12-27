"""
Studio Product Render — Smartwatch on a Curved Studio Backdrop (Cyc)
Standalone Blender script. Run inside Blender (Blender > Scripting) or with
`blender --python this_script.py`.

Builds:
  * Curved studio backdrop (cyc) with matte PBR material
  * Smartwatch product: glossy metal case, glossy glass screen, matte silicone band
  * 3-point Area lighting (key, fill, rim)
  * Camera framing with DOF
  * Cycles + EEVEE render settings
"""

import bpy
import math
import os
from mathutils import Vector

# ---------------------------------------------------------------------------
# Scene cleanup
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                  bpy.data.cameras, bpy.data.curves):
        try:
            block.remove()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def new_material(name, base_color, metallic=0.0, roughness=0.5,
                 emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def shade_smooth(obj):
    for poly in obj.data.polygons:
        poly.use_smooth = True


def add_bevel(obj, amount=0.02, segments=4):
    mod = obj.modifiers.new(name="Bevel", type='BEVEL')
    mod.width = amount
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle = math.radians(30)


# ---------------------------------------------------------------------------
# Curved studio backdrop (cyc)
# ---------------------------------------------------------------------------
def build_backdrop():
    """
    Sweep a profile (floor -> quarter-circle fillet -> vertical wall) along X.
    Profile is generated procedurally so curvature is smooth.
    """
    # Profile parameters
    floor_len = 6.0          # floor extends toward camera (-Y)
    fillet_r = 2.0           # radius of the curved transition
    wall_len = 6.0           # vertical wall height
    half_width = 6.0         # extrusion half-width along X

    # Build profile points in the Y-Z plane
    profile = []
    # Floor section (flat, going from y = +fillet_r toward -Y)
    profile.append((fillet_r, 0.0))
    profile.append((-floor_len + fillet_r, 0.0))
    # Quarter-circle fillet: center at (0, fillet_r), from angle -90deg to 0deg
    steps = 16
    for i in range(steps + 1):
        a = -math.pi / 2 + (math.pi / 2) * (i / steps)
        y = fillet_r * math.cos(a)
        z = fillet_r * math.sin(a) + fillet_r  # z offset so floor sits at z=0
        # shift so the arc connects floor (z=0) to wall (y=0)
        profile.append((y, z))
    # Wall section (vertical, going up)
    profile.append((0.0, fillet_r + wall_len))

    # Extrude along X
    verts = []
    faces = []
    n = len(profile)
    for xi in (-half_width, half_width):
        for (y, z) in profile:
            verts.append((xi, y, z))

    for i in range(n - 1):
        a = i
        b = i + 1
        c = i + 1 + n
        d = i + n
        faces.append((a, b, c, d))

    mesh = bpy.data.meshes.new("BackdropMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("StudioBackdrop", mesh)
    bpy.context.collection.objects.link(obj)
    shade_smooth(obj)

    matte = new_material("BackdropMatte", (0.85, 0.85, 0.85),
                         metallic=0.0, roughness=0.9)
    obj.data.materials.append(matte)
    return obj


# ---------------------------------------------------------------------------
# Smartwatch product
# ---------------------------------------------------------------------------
def build_watch():
    """
    Sleek smartwatch: rounded metal case, glossy glass screen face,
    matte silicone band, and a side crown button.
    """
    parts = []

    # --- Case (rounded rectangular body) ---
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    case = bpy.context.active_object
    case.name = "WatchCase"
    case.scale = (0.9, 1.1, 0.28)          # width, depth, thickness
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(case, amount=0.12, segments=6)
    shade_smooth(case)
    case.data.materials.append(
        new_material("CaseGlossyMetal", (0.75, 0.76, 0.78),
                     metallic=1.0, roughness=0.18))
    parts.append(case)

    # --- Screen (inset glossy black glass face) ---
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.78))
    screen = bpy.context.active_object
    screen.name = "WatchScreen"
    screen.scale = (0.78, 0.98, 0.04)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(screen, amount=0.03, segments=4)
    shade_smooth(screen)
    screen.data.materials.append(
        new_material("ScreenGlossyGlass", (0.02, 0.02, 0.03),
                     metallic=0.0, roughness=0.05,
                     emission=(0.05, 0.12, 0.25), emission_strength=2.0))
    parts.append(screen)

    # --- Crown button (side knob) ---
    bpy.ops.mesh.primitive_cylinder_add(radius=0.09, depth=0.16,
                                        location=(0.55, 0.25, 0.55),
                                        rotation=(0, math.radians(90), 0))
    crown = bpy.context.active_object
    crown.name = "WatchCrown"
    shade_smooth(crown)
    crown.data.materials.append(
        new_material("CrownMetal", (0.6, 0.6, 0.62),
                     metallic=1.0, roughness=0.35))
    parts.append(crown)

    # --- Band (matte silicone strap, two segments) ---
    for sign, label in ((1, "BandTop"), (-1, "BandBottom")):
        bpy.ops.mesh.primitive_cube_add(size=1.0,
                                        location=(0, sign * 1.4, 0.35))
        band = bpy.context.active_object
        band.name = label
        band.scale = (0.55, 1.2, 0.12)
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(band, amount=0.06, segments=4)
        shade_smooth(band)
        band.data.materials.append(
            new_material(f"BandMatte_{label}", (0.08, 0.09, 0.12),
                         metallic=0.0, roughness=0.85))
        parts.append(band)

    # Group everything under an empty for easy transform
    root = bpy.data.objects.new("WatchRoot", None)
    bpy.context.collection.objects.link(root)
    for p in parts:
        p.parent = root
    return root


# ---------------------------------------------------------------------------
# 3-Point Area Lighting
# ---------------------------------------------------------------------------
def build_lighting():
    """Key (front-right), Fill (front-left, softer), Rim (back, edge highlight)."""
    lights = []

    def area_light(name, location, rotation, energy, size, color=(1, 1, 1)):
        data = bpy.data.lights.new(name, type='AREA')
        data.energy = energy
        data.shape = 'RECTANGLE'
        data.size = size[0]
        data.size_y = size[1]
        data.color = color
        obj = bpy.data.objects.new(name, data)
        obj.location = location
        obj.rotation_euler = rotation
        bpy.context.collection.objects.link(obj)
        lights.append(obj)
        return obj

    # Key light: above-front-right, angled down at the product
    area_light("KeyLight",
               location=(3.5, -3.0, 4.0),
               rotation=(math.radians(55), 0, math.radians(35)),
               energy=800, size=(3.0, 3.0))

    # Fill light: front-left, lower energy, larger & softer
    area_light("FillLight",
               location=(-3.5, -2.5, 2.0),
               rotation=(math.radians(70), 0, math.radians(-40)),
               energy=300, size=(4.0, 4.0),
               color=(0.95, 0.97, 1.0))

    # Rim light: behind, high, to separate product from backdrop
    area_light("RimLight",
               location=(0.0, 3.5, 4.5),
               rotation=(math.radians(-60), 0, 0),
               energy=600, size=(2.0, 2.0),
               color=(1.0, 0.98, 0.95))

    return lights


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
def build_camera(target=(0, 0, 0.6)):
    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.lens = 85
    cam_data.sensor_width = 36
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 5.6

    cam = bpy.data.objects.new("StudioCam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.0, -6.5, 2.2)

    # Aim the camera at the product
    direction = (Vector(target) - cam.location).normalized()
    rot_quat = direction.to_track_quat('-Z', 'Y')
    cam.rotation_euler = rot_quat.to_euler()

    bpy.context.scene.camera = cam
    return cam


# ---------------------------------------------------------------------------
# Render settings
# ---------------------------------------------------------------------------
def configure_render():
    scene = bpy.context.scene

    # World: soft neutral studio ambient
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("StudioWorld")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.05, 0.05, 0.06, 1.0)
        bg.inputs["Strength"].default_value = 0.4

    # Cycles
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 256
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'

    # EEVEE (kept configured so the scene can be switched quickly)
    # (Blender 2.8+ uses 'BLENDER_EEVEE_NEXT' in 4.x; fall back gracefully)
    try:
        scene.render.engine = 'BLENDER_EEVEE_NEXT'
        scene.eevee.taa_render_samples = 64
        scene.eevee.use_shadows = True
        scene.eevee.use_bloom = True if hasattr(scene.eevee, "use_bloom") else None
    except Exception:
        try:
            scene.render.engine = 'BLENDER_EEVEE'
            scene.eevee.taa_render_samples = 64
        except Exception:
            pass

    # Color management for a clean product look
    try:
        scene.view_settings.view_transform = 'Filmic'
        scene.view_settings.look = 'Medium Contrast'
    except Exception:
        scene.view_settings.view_transform = 'Standard'

    # Switch back to Cycles as the primary engine
    scene.render.engine = 'CYCLES'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    clear_scene()
    build_backdrop()
    build_watch()
    build_lighting()
    build_camera(target=(0, 0, 0.6))
    configure_render()

    # Optional: render a preview
    out_path = os.path.join(bpy.app.tempdir, "studio_product_render.png")
    bpy.context.scene.render.filepath = out_path
    # Uncomment the line below to actually render:
    # bpy.ops.render.render(write_still=True)

    print("Studio scene built. Render filepath:", out_path)


if __name__ == "__main__":
    main()