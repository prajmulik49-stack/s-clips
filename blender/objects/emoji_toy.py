"""Emoji Toy Forge (spec §4.4 builder 1): flattened Noto/Fluent SVG -> glossy extruded toy.

Input is the *cleaned* SVG written by engine/assets/emoji_svg.py (gradients already flattened to
their dominant stop). Each path becomes a slab; slabs are z-stacked front-to-back in paint order so
details sit on top like a toy, with a round bevel and the house glossy material. Follows the Lathe
Kit conventions: upright (Z up), front toward −Y, base on z=0, centred on the origin.
"""
from __future__ import annotations

import math

import bpy
from lathe_kit import Built, glossy
from mathutils import Vector


def _color_of(ob: bpy.types.Object) -> tuple[float, float, float]:
    mats = ob.data.materials
    if mats and mats[0] is not None:
        m = mats[0]
        if m.use_nodes and m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    return tuple(n.inputs["Base Color"].default_value[:3])
        return tuple(m.diffuse_color[:3])
    return (0.5, 0.5, 0.5)


def build(ctx: dict) -> Built:
    svg = ctx["svg"]
    before = set(bpy.data.objects)
    bpy.ops.import_curve.svg(filepath=svg)
    curves = sorted((o for o in bpy.data.objects if o not in before and o.type == "CURVE"),
                    key=lambda o: o.name)
    if not curves:
        raise RuntimeError(f"SVG import produced no curves: {svg}")
    bpy.context.view_layer.update()
    # overall size in world units (importer scale is arbitrary)
    xs, ys = [], []
    for o in curves:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            xs.append(w.x)
            ys.append(w.y)
    S = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    n = len(curves)
    half = 0.030 * S                                   # slab half-thickness
    zstep = min(0.016 * S, 0.10 * S / max(n, 1))      # whole stack stays toy-thin
    colors: dict[tuple, bpy.types.Material] = {}
    meshes = []
    for i, o in enumerate(curves):
        col = _color_of(o)
        sx = abs(o.scale.x) or 1.0
        cu = o.data
        cu.dimensions = "2D"
        cu.fill_mode = "BOTH"
        cu.extrude = half / sx
        cu.bevel_depth = 0.010 * S / sx
        cu.bevel_resolution = 3
        cu.resolution_u = 12
        o.location.z = i * zstep
        key = tuple(round(c, 3) for c in col)
        if key not in colors:
            colors[key] = glossy(f"toy_{len(colors)}", col, rough=0.28, coat=0.7, spec=0.55)
        cu.materials.clear()
        cu.materials.append(colors[key])
        bpy.context.view_layer.objects.active = o
        for ob in bpy.context.selected_objects:
            ob.select_set(False)
        o.select_set(True)
        bpy.ops.object.convert(target="MESH")
        meshes.append(bpy.context.view_layer.objects.active)
    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = "toy"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for p in ob.data.polygons:
        p.use_smooth = True
    # picture plane XY -> stand it up: +Z normal -> −Y (faces the camera), SVG up (+Y) -> +Z
    ob.rotation_euler = (math.radians(90), 0, 0)
    bpy.ops.object.transform_apply(rotation=True)
    bb = [Vector(c) for c in ob.bound_box]
    cx = (min(v.x for v in bb) + max(v.x for v in bb)) / 2
    cy = (min(v.y for v in bb) + max(v.y for v in bb)) / 2
    zmin = min(v.z for v in bb)
    ob.data.transform(__import__("mathutils").Matrix.Translation((-cx, -cy, -zmin)))
    bpy.context.view_layer.update()
    h = max(v.z for v in (Vector(c) for c in ob.bound_box))
    depth = max(v.y for v in (Vector(c) for c in ob.bound_box))
    width = max(v.x for v in (Vector(c) for c in ob.bound_box))
    face_z = ctx.get("face_z", 0.62) * h
    return Built(objects=[ob], face=(0.0, -depth, face_z), face_radius=min(width * 0.45, 0.45 * h),
                 notes={"layers": n, "colors": len(colors), "size": S})
