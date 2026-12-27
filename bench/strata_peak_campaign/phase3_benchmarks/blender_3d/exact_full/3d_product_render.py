"""
Studio product render: sleek smartwatch on a curved studio backdrop (cyc wall).
- Procedural geometry (case, glass screen, crown, matte silicone band)
- Glossy + matte PBR materials
- 3-point Area lighting (key / fill / rim)
- Cycles + EEVEE render settings
- Framed camera with DOF

Standalone: run with `blender --python this_script.py` or inside Blender's editor.
"""

import bpy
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


def new_mesh_object(name, mesh):
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def make_material(name, base_color, metallic=0.0, roughness=0.5,
                  emission=None, emission_strength=0.0, coat=0.0,
                  coat_roughness=0.03):
    """PBR material that works in Cycles and (mostly) EEVEE."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness

    # Blender 3.x vs 4.x naming for the clearcoat input
    coat_key = "Coat Weight" if "Coat Weight" in bsdf.inputs else "Clearcoat"
    coat_rough_key = ("Coat Roughness" if "Coat Roughness" in bsdf.inputs
                      else "Clearcoat Roughness")
    if coat_key in bsdf.inputs:
        bsdf.inputs[coat_key].default_value = coat
    if coat_rough_key in bsdf.inputs:
        bsdf.inputs[coat_rough_key].default_value = coat_roughness

    if emission is not None and emission_strength > 0.0:
        em_key = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
        bsdf.inputs[em_key].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def add_bevel(obj, width=0.02, segments=6):
    mod = obj.modifiers.new(name="Bevel", type='BEVEL')
    mod.width = width
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle_limit = math.radians(40)
    return mod


def shade_smooth(obj, angle=45):
    for poly in obj.data.polygons:
        poly.use_smooth = True
    # Smooth-by-angle equivalent (works in all versions)
    mod = obj.modifiers.new(name="SmoothAngle", type='EDGE_SPLIT')
    mod.split_angle = math.radians(angle)


# ----------------------------------------------------------------------------
# Curved studio backdrop (cyclorama: floor sweeping into a vertical wall)
# ----------------------------------------------------------------------------

def build_backdrop():
    """
    Profile in the Y-Z plane: flat floor from y=-4 to y=0.5, then a quarter
    arc of radius R rising to a vertical wall. Extruded along X.
    """
    R = 2.0                 # fillet radius
    floor_end = 0.5         # y where the curve starts
    wall_top = 4.0          # z of the wall top
    half_width = 6.0        # extrusion along X
    arc_steps = 24

    profile = [(-4.0, 0.0)]
    for i in range(arc_steps + 1):
        t = (math.pi / 2) * (i / arc_steps)
        y = floor_end + R * math.sin(t)
        z = R * (1 - math.cos(t))
        profile.append((y, z))
    profile.append((floor_end + R, wall_top))

    verts = []
    for (y, z) in profile:
        verts.append((-half_width, y, z))
        verts.append(( half_width, y, z))

    faces = []
    for i in range(len(profile) - 1):
        a = 2 * i
        faces.append((a, a + 1, a + 3, a + 2))

    mesh = bpy.data.meshes.new("BackdropMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = new_mesh_object("StudioBackdrop", mesh)
    shade_smooth(obj, angle=60)
    obj.data.materials.append(
        make_material("Backdrop_Matte", (0.85, 0.85, 0.87),
                      metallic=0.0, roughness=0.9)
    )
    return obj


# ----------------------------------------------------------------------------
# Smartwatch
# ----------------------------------------------------------------------------

def build_watch():
    parts = []

    # --- Case: rounded rectangular slab -------------------------------
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.55))
    case = bpy.context.active_object
    case.name = "WatchCase"
    case.scale = (0.42, 0.50, 0.12)          # ~36 x 42 x 12 mm at 1:10 scale
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(case, width=0.09, segments=8)
    shade_smooth(case, angle=40)
    case.data.materials.append(
        make_material("Case_GlossyMetal", (0.75, 0.76, 0.78),
                      metallic=1.0, roughness=0.18, coat=0.4)
    )
    parts.append(case)

    # --- Glass screen (glossy, slightly domed) ------------------------
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.665))
    glass = bpy.context.active_object
    glass.name = "WatchGlass"
    glass.scale = (0.36, 0.44, 0.02)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(glass, width=0.03, segments=6)
    shade_smooth(glass, angle=40)
    glass.data.materials.append(
        make_material("Glass_Glossy", (0.02, 0.02, 0.03),
                      metallic=0.0, roughness=0.05, coat=1.0,
                      coat_roughness=0.02)
    )
    parts.append(glass)

    # --- Emissive display panel under the glass -----------------------
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0.655))
    screen = bpy.context.active_object
    screen.name = "WatchScreen"
    screen.scale = (0.32, 0.40, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    screen.data.materials.append(
        make_material("Screen_Emissive", (0.0, 0.0, 0.0),
                      roughness=0.4,
                      emission=(0.15, 0.55, 1.0), emission_strength=4.0)
    )
    parts.append(screen)

    # --- Crown button (glossy metal cylinder) -------------------------
    bpy.ops.mesh.primitive_cylinder_add(radius=0.045, depth=0.06,
                                        location=(0.44, 0.12, 0.55),
                                        rotation=(0, math.radians(90), 0),
                                        vertices=32)
    crown = bpy.context.active_object
    crown.name = "WatchCrown"
    add_bevel(crown, width=0.012, segments=4)
    shade_smooth(crown, angle=40)
    crown.data.materials.append(
        make_material("Crown_GlossyMetal", (0.55, 0.56, 0.58),
                      metallic=1.0, roughness=0.25)
    )
    parts.append(crown)

    # --- Matte silicone band: two curved straps -----------------------
    band_mat = make_material("Band_Matte", (0.08, 0.09, 0.11),
                             metallic=0.0, roughness=0.85)

    for side, sign in (("Front", 1), ("Back", -1)):
        curve = bpy.data.curves.new(f"BandCurve_{side}", type='CURVE')
        curve.dimensions = '3D'
        spline = curve.splines.new('BEZIER')
        spline.bezier_points.add(2)

        pts = spline.bezier_points
        # Start at case edge, arc down and away
        pts[0].co = Vector((0, sign * 0.48, 0.55))
        pts[1].co = Vector((0, sign * 0.85, 0.30))
        pts[2].co = Vector((0, sign * 0.95, 0.05))
        for p in pts:
            p.handle_left_type = 'AUTO'
            p.handle_right_type = 'AUTO'

        curve.bevel_depth = 0.055
        curve.bevel_resolution = 6
        curve.resolution_u = 24
        curve.extrude = 0.16          # flatten into a strap-like ribbon
        # Extrude is along local Z of the curve; rotate so it lies flat
        band = bpy.data.objects.new(f"Band_{side}", curve)
        bpy.context.collection.objects.link(band)
        band.rotation_euler = (0, 0, math.radians(90))
        band.data.materials.append(band_mat)
        parts.append(band)

    # Group everything under an empty for easy placement
    root = bpy.data.objects.new("WatchRoot", None)
    bpy.context.collection.objects.link(root)
    for p in parts:
        p.parent = root

    # Tilt the watch slightly toward camera for a hero angle
    root.rotation_euler = (math.radians(-18), 0, math.radians(25))
    root.location = (0, 0, 0.02)
    return root


# ----------------------------------------------------------------------------
# 3-point Area lighting
# ----------------------------------------------------------------------------

def add_area_light(name, location, rotation_deg, size, energy, color=(1, 1, 1)):
    light_data = bpy.data.lights.new(name, type='AREA')
    light_data.energy = energy
    light_data.size = size
    light_data.color = color
    light_data.shape = 'RECTANGLE'
    light_data.size_y = size * 0.6

    obj = bpy.data.objects.new(name, light_data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = tuple(math.radians(a) for a in rotation_deg)
    return obj


def setup_lighting():
    # Key: large soft box, upper-front-left, warm-neutral
    add_area_light("Key_Area", (-2.2, -2.4, 3.0),
                   rotation_deg=(55, 0, -40), size=2.5,
                   energy=600, color=(1.0, 0.97, 0.93))

    # Fill: lower-power broad source, front-right, cooler
    add_area_light("Fill_Area", (2.6, -2.0, 1.6),
                   rotation_deg=(70, 0, 45), size=3.0,
                   energy=180, color=(0.92, 0.95, 1.0))

    # Rim: behind/above, narrow strip to edge-light the case
    add_area_light("Rim_Area", (0.5, 2.6, 2.8),
                   rotation_deg=(-55, 0, 175), size=1.2,
                   energy=450, color=(1.0, 1.0, 1.0))

    # Very low ambient so shadows don't crush
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.03, 0.03, 0.035, 1.0)
        bg.inputs[1].default_value = 0.3


# ----------------------------------------------------------------------------
# Camera framing
# ----------------------------------------------------------------------------

def setup_camera(target_location=(0, 0, 0.55)):
    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.lens = 85                 # product-photography focal length
    cam_data.sensor_width = 36
    cam_data.clip_start = 0.01

    # Shallow depth of field focused on the watch
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 4.0

    cam = bpy.data.objects.new("StudioCam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (1.6, -2.6, 1.4)

    # Aim at the watch
    direction = Vector(target_location) - cam.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    cam.rotation_euler = rot_quat.to_euler()
    cam_data.dof.focus_distance = direction.length

    bpy.context.scene.camera = cam
    return cam


# ----------------------------------------------------------------------------
# Render settings (Cycles + EEVEE)
# ----------------------------------------------------------------------------

def setup_render(engine='CYCLES'):
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '16'

    if engine == 'CYCLES':
        prefs = scene.cycles
        prefs.device = 'CPU'
        # Use GPU if available
        try:
            prefs.device = 'GPU'
            prefs.samples = 256
            prefs.use_denoising = True
            prefs.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        except TypeError:
            prefs.device = 'CPU'
            prefs.samples = 128
            prefs.use_denoising = True
        prefs.max_bounces = 8
        prefs.glossy_bounces = 6
        prefs.transparent_max_bounces = 8
        prefs.caustics_reflective = True
        prefs.caustics_refractive = False
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.01

    else:  # EEVEE / EEVEE Next
        eevee = getattr(scene, "eevee", None)
        if eevee is not None:
            eevee.taa_render_samples = 128
            if hasattr(eevee, "use_raytracing"):
                eevee.use_raytracing = True
            if hasattr(eevee, "use_shadows"):
                eevee.use_shadows = True
            if hasattr(eevee, "use_bloom"):
                eevee.use_bloom = False

    # Filmic / AgX view transform for a clean studio look
    try:
        scene.view_settings.view_transform = 'AgX'
    except TypeError:
        scene.view_settings.view_transform = 'Filmic'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    clear_scene()
    build_backdrop()
    build_watch()
    setup_lighting()
    setup_camera(target_location=(0, 0, 0.55))
    setup_render(engine='CYCLES')

    # Render to file
    import os