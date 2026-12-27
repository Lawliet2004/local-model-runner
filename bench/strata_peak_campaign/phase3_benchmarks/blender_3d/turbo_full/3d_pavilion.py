"""
Procedural classical pavilion built entirely with bpy (no external assets).

- Raised plinth floor
- 6 cylindrical columns arranged in a rectangle
- Pitched (gable) roof
- Procedural PBR marble material (Principled BSDF)
- Sun light
- Camera aimed at the pavilion
- Renders to /tmp/pavilion.png

Run with:  blender --background --python pavilion.py
      or:  python pavilion.py   (with the bpy module installed)
"""

import math
import os

import bpy
from mathutils import Vector

OUTPUT_PATH = "/tmp/pavilion.png"

# ----------------------------------------------------------------------
# Scene / object helpers
# ----------------------------------------------------------------------


def clear_scene():
    """Remove every object and orphan data-block so the script is re-runnable."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.curves, bpy.data.node_groups):
        for block in list(coll):
            try:
                coll.remove(block)
            except Exception:
                pass

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True,
                                   do_recursive=True)


def link(obj):
    """Link an object into the scene's active collection."""
    bpy.context.scene.collection.objects.link(obj)
    return obj


def new_mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate()
    mesh.update()
    return link(bpy.data.objects.new(name, mesh))


def shade_smooth(obj):
    """Smooth-shade the mesh; use auto-smooth normals where available."""
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if hasattr(obj.data, "use_auto_smooth"):          # Blender <= 4.0
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = math.radians(40.0)
    elif hasattr(obj.data, "set_auto_smooth"):        # Blender 4.1+
        try:
            obj.data.set_auto_smooth(math.radians(40.0))
        except Exception:
            pass


def add_cylinder(name, radius, depth, location, segments=32):
    """Create a cylinder mesh manually (avoids operator-selection issues)."""
    verts, faces = [], []
    z0, z1 = -depth * 0.5, depth * 0.5

    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        verts.append((radius * math.cos(a), radius * math.sin(a), z0))
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        verts.append((radius * math.cos(a), radius * math.sin(a), z1))

    faces.append(list(range(segments - 1, -1, -1)))          # bottom cap
    faces.append(list(range(segments, 2 * segments)))        # top cap
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, j + segments, i + segments])     # side quads

    obj = new_mesh_object(name, verts, faces)
    obj.location = location
    shade_smooth(obj)
    return obj


def add_box(name, size, location):
    """Create an axis-aligned box mesh manually. size = (x, y, z) full extents."""
    sx, sy, sz = (v * 0.5 for v in size)
    verts = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
             (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7),
             (0, 1, 5, 4), (1, 2, 6, 5),
             (2, 3, 7, 6), (3, 0, 4, 7)]
    obj = new_mesh_object(name, verts, faces)
    obj.location = location
    return obj


def assign(obj, material):
    if not obj.data.materials:
        obj.data.materials.append(material)
    else:
        obj.data.materials[0] = material


# ----------------------------------------------------------------------
# Procedural marble material (PBR, Principled BSDF)
# ----------------------------------------------------------------------


def _set_input(node, names, value):
    """Set the first available socket name; keeps the script version-proof."""
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return True
    return False


def build_marble_material():
    """
    Veined marble: two noise textures (large cloud pattern + fine vein pattern)
    driving a colour ramp, mixed into the Base Color, with roughness variation
    and a subtle bump. Fully procedural, no image textures.
    """
    mat = bpy.data.materials.new("Marble_PBR")
    mat.use_nodes = True

    nt = mat.node_tree
    for node in list(nt.nodes):
        nt.nodes.remove(node)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (600, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # --- Base colour: veined marble ramp -------------------------------
    tex_co = nt.nodes.new("ShaderNodeTexCoord")
    tex_co.location = (-1100, 0)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-900, 0)
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
    nt.links.new(tex_co.outputs["Object"], mapping.inputs["Vector"])

    # Large-scale cloud pattern (marble body colour)
    noise_body = nt.nodes.new("ShaderNodeTexNoise")
    noise_body.location = (-700, 200)
    noise_body.inputs["Scale"].default_value = 2.5
    noise_body.inputs["Detail"].default_value = 6.0
    noise_body.inputs["Roughness"].default_value = 0.55
    nt.links.new(mapping.outputs["Vector"], noise_body.inputs["Vector"])

    # Fine vein pattern (distorted by the body noise -> classic marble veining)
    noise_vein = nt.nodes.new("ShaderNodeTexNoise")
    noise_vein.location = (-700, -100)
    noise_vein.inputs["Scale"].default_value = 7.0
    noise_vein.inputs["Detail"].default_value = 8.0
    noise_vein.inputs["Roughness"].default_value = 0.6
    nt.links.new(mapping.outputs["Vector"], noise_vein.inputs["Vector"])

    distort = nt.nodes.new("ShaderNodeVectorMath")
    distort.location = (-880, -250)
    distort.operation = "ADD"
    nt.links.new(mapping.outputs["Vector"], distort.inputs[0])
    nt.links.new(noise_body.outputs["Fac"], distort.inputs[1])
    nt.links.new(distort.outputs["Vector"], noise_vein.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-450, 100)
    ramp.color_ramp.interpolation = "B_SPLINE"
    e0, e1 = ramp.color_ramp.elements
    e0.position = 0.35
    e0.color = (0.94, 0.93, 0.90, 1.0)      # warm white marble body
    e1.position = 0.62
    e1.color = (0.42, 0.44, 0.48, 1.0)      # cool grey veining
    mid = ramp.color_ramp.elements.new(0.50)
    mid.color = (0.78, 0.79, 0.80, 1.0)
    nt.links.new(noise_body.outputs["Fac"], ramp.inputs["Fac"])

    vein_ramp = nt.nodes.new("ShaderNodeValToRGB")
    vein_ramp.location = (-450, -200)
    vein_ramp.color_ramp.interpolation = "B_SPLINE"
    v0, v1 = vein_ramp.color_ramp.elements
    v0.position = 0.42
    v0.color = (0.0, 0.0, 0.0, 1.0)         # black (veins)
    v1.position = 0.55
    v1.color = (1.0, 1.0, 1.0, 1.0)         # white (no veins)
    nt.links.new(noise_vein.outputs["Fac"], vein_ramp.inputs["Fac"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.location = (-150, 0)
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.75
    nt.links.new(ramp.outputs["Color"], mix.inputs[6])   # A
    nt.links.new(vein_ramp.outputs["Color"], mix.inputs[7])  # B
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    # --- Roughness variation (polished stone with slightly worn veins) ---
    rough_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rough_ramp.location = (-150, -350)
    rough_ramp.color_ramp.elements[0].position = 0.35
    rough_ramp.color_ramp.elements[0].color = (0.12, 0.12, 0.12, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.75
    rough_ramp.color_ramp.elements[1].color = (0.45, 0.45, 0.45, 1.0)
    nt.links.new(noise_body.outputs["Fac"], rough_ramp.inputs["Fac"])
    nt.links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])

    # --- Metallic / Specular defaults -----------------------------------
    _set_input(bsdf, ("Metallic",), 0.0)
    _set_input(bsdf, ("Specular", "Specular IOR Level"), 0.5)
    _set_input(bsdf, ("IOR",), 1.58)
    _set_input(bsdf, ("Transmission", "Transmission Weight"), 0.0)
    _set_input(bsdf, ("Subsurface", "Subsurface Weight"), 0.0)

    # --- Subtle bump from the vein noise --------------------------------
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (250, -300)
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(noise_vein.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


# ----------------------------------------------------------------------
# Pavilion geometry
# ----------------------------------------------------------------------


def build_pavilion():
    marble = build_marble_material()

    # --- Layout constants ------------------------------------------------
    col_radius = 0.28
    col_height = 3.0
    plinth_top = 0.45                 # raised floor level
    x_span = 6.0                      # column spacing along X
    y_span = 4.0                      # column spacing along Y
    plinth_margin = 0.9               # plinth overhang beyond columns

    parts = []

    # --- 1. Raised plinth floor ------------------------------------------
    plinth_w = x_span + 2.0 * plinth_margin
    plinth_d = y_span + 2.0 * plinth_margin
    plinth = add_box("Plinth", (plinth_w, plinth_d, plinth_top),
                     (0.0, 0.0, plinth_top * 0.5))
    parts.append(plinth)

    # Thin step below the plinth (stylobate base) for a classical profile
    step = add_box("Plinth_Step",
                   (plinth_w + 0.6, plinth_d + 0.6, 0.18),
                   (0.0, 0.0, -0.09))
    parts.append(step)

    # --- 2. Six cylindrical columns in a rectangle -----------------------
    # 3 along +Y, 3 along -Y  ->  a 3 x 2 rectangular colonnade (6 columns)
    column_z = plinth_top + col_height * 0.5
    for i, x in enumerate((-x_span * 0.5, 0.0, x_span * 0.5)):
        for y in (-y_span * 0.5, y_span * 0.5):
            col = add_cylinder(f"Column_{i}_{1 if y < 0 else 2}",
                               col_radius, col_height,
                               (x, y, column_z), segments=32)
            parts.append(col)

            # Simple capital / base discs for a classical look
            cap = add_cylinder(col.name + "_Capital",
                               col_radius * 1.45, 0.16,
                               (x, y, plinth_top + col_height - 0.08))
            base = add_cylinder(col.name + "_Base",
                                col_radius * 1.35, 0.12,
                                (x, y, plinth_top + 0.06))
            parts.extend([cap, base])

    # --- 3. Entablature slab (architrave) --------------------------------
    ent_w = x_span + 2.0 * plinth_margin
    ent_d = y_span + 2.0 * plinth_margin
    ent_h = 0.35
    ent_z = plinth_top + col_height + ent_h * 0.5
    entablature = add_box("Entablature", (ent_w, ent_d, ent_h), (0.0, 0.0, ent_z))
    parts.append(entablature)

    # --- 4. Pitched (gable) roof -----------------------------------------
    roof_base_z = ent_z + ent_h * 0.5
    ridge_z = roof_base_z + 1.1
    overhang = 0.55
    rw = ent_w * 0.5 + overhang
    rd = ent_d * 0.5 + overhang

    verts = [
        (-rw, -rd, roof_base_z),   # 0
        (rw, -rd, roof_base_z),    # 1
        (rw, rd, roof_base_z),     # 2
        (-rw, rd, roof_base_z),    # 3
        (0.0, -rd, ridge_z),       # 4  ridge endpoints (along Y)
        (0.0, rd, ridge_z),        # 5
    ]
    faces = [
        (0, 1, 4),        # front slope (gable end, -Y)
        (2, 3, 5),        # back slope  (gable end, +Y)
        (1, 2, 5, 4),     # +X slope
        (3, 0, 4, 5),     # -X slope
        (3, 2, 1, 0),     # underside / eaves slab
    ]
    roof = new_mesh_object("Roof_Pitched", verts, faces)
    parts.append(roof)

    # --- 5. Apply the marble PBR material to the whole structure ---------
    for obj in parts:
        assign(obj, marble)

    return parts, roof_base_z, ridge_z


# ----------------------------------------------------------------------
# Lighting and camera
# ----------------------------------------------------------------------


def add_sun(name="Sun", energy=4.0, angle_deg=45.0):
    light_data = bpy.data.lights.new(name, type="SUN")
    light_data.energy = energy
    light_data.angle = math.radians(2.0)      # slightly soft shadows
    light_data.color = (1.0,