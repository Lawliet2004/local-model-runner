"""
Procedural classical pavilion built entirely with bpy (no external assets).

- Raised plinth floor
- 6 cylindrical columns arranged in a rectangle (2 rows x 3 columns)
- Pitched (gable) roof
- Procedural PBR marble material on a Principled BSDF
- Sun light + camera aimed at the pavilion
- Renders to /tmp/pavilion.png

Run with:  blender --background --python pavilion.py
      or:  python pavilion.py   (with the bpy module installed)
"""

import math
import os

import bpy
import bmesh
from mathutils import Vector

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
PLINTH_SIZE = (9.0, 6.0, 0.45)      # x, y, z
PLINTH_TOP = PLINTH_SIZE[2]         # z where columns start

COL_RADIUS = 0.32
COL_HEIGHT = 3.0
COL_X = (-3.2, 0.0, 3.2)            # 3 positions along the long side
COL_Y = (-2.0, 2.0)                 # 2 rows -> 6 columns total

ROOF_OVERHANG = 0.6
ROOF_THICKNESS = 0.28
ROOF_RISE = 1.1                     # ridge height above the eaves

RENDER_PATH = "/tmp/pavilion.png"
RESOLUTION = (1280, 720)


# ----------------------------------------------------------------------
# Scene helpers
# ----------------------------------------------------------------------
def clear_scene():
    """Remove every object/data block from the current file."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                  bpy.data.cameras, bpy.data.curves, bpy.data.node_groups):
        for item in list(block):
            try:
                block.remove(item)
            except Exception:
                pass


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def mesh_from_bmesh(name, bm):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    link(obj)
    return obj


def make_box(name, size, location):
    """Axis-aligned box centred at `location`."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    obj = mesh_from_bmesh(name, bm)
    obj.location = location
    return obj


def make_cylinder(name, radius, depth, location, segments=32):
    """Z-aligned cylinder centred at `location`."""
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    obj = mesh_from_bmesh(name, bm)
    obj.location = location
    return obj


def make_gable_roof(name, half_width, half_span, eave_z, rise, thickness):
    """
    Solid gable roof. Ridge runs along +X/-X at y=0; the two slopes rise
    from the eaves (y = +/-half_span) to the ridge (y = 0).
    """
    bm = bmesh.new()

    # Cross-section points in the YZ plane (x = -half_width .. +half_width)
    eave_a = Vector((0.0, -half_span, eave_z))
    ridge = Vector((0.0, 0.0, eave_z + rise))
    eave_b = Vector((0.0, half_span, eave_z))

    # Underside (bottom) polyline: eave -> ridge -> eave
    bottom = [eave_a, ridge, eave_b]
    # Top polyline offset straight up by the slab thickness
    top = [p + Vector((0.0, 0.0, thickness)) for p in bottom]

    verts = []
    for x in (-half_width, half_width):
        for p in bottom:
            verts.append(bm.verts.new(Vector((x, p.y, p.z))))
        for p in top:
            verts.append(bm.verts.new(Vector((x, p.y, p.z))))

    n = len(bottom)  # 3 points per profile

    def idx(side, i):
        return side * (2 * n) + i

    # Side walls (the two long faces at x = +/- half_width)
    for side in (0, 1):
        for i in range(n - 1):
            bm.faces.new((
                verts[idx(side, i)],
                verts[idx(side, i + 1)],
                verts[idx(side, n + i + 1)],
                verts[idx(side, n + i)],
            ))
        # end caps closing the profile
        bm.faces.new((
            verts[idx(side, n - 1)],
            verts[idx(side, 0)],
            verts[idx(side, n)],
            verts[idx(side, 2 * n - 1)],
        ))

    # Bottom faces (two slopes) and top faces (two slopes)
    for i in range(n - 1):
        bm.faces.new((