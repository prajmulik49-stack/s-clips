"""Lathe Kit (spec §4.4, builder 2): parametric recipes = 2-D profile curve spun around Z + small
parts (stem, leaf). Real round 3-D volume, glossy toy plastic, no AI, no downloads.

A *recipe* is ``fn(ctx) -> list[Object]`` registered in RECIPES. Every recipe builds an upright
object (Z up, front toward −Y), **1.0 BU tall with its base on z=0 centred on the origin**, plus a
``face`` anchor ``(x, y, z)`` in that normalised space where the googly eyes go.

M2 ships ``fruit_round`` (apple; orange/tomato are the same recipe with other params).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Vector


@dataclass
class Built:
    objects: list[bpy.types.Object]
    face: tuple[float, float, float]        # eye-pair centre, normalised object space
    face_radius: float                      # body radius at the face height (for turntable decals)
    notes: dict = field(default_factory=dict)


def catmull(points: list[tuple[float, float]], samples: int = 6) -> list[tuple[float, float]]:
    """Centripetal-ish Catmull-Rom through ``points`` (endpoints duplicated)."""
    p = [points[0], *points, points[-1]]
    out: list[tuple[float, float]] = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for s in range(samples):
            t = s / samples
            t2, t3 = t * t, t * t * t
            out.append(tuple(
                0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                       + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3) for k in (0, 1)))
    out.append(points[-1])
    return out


def spin_profile(profile: list[tuple[float, float]], steps: int = 64, name: str = "body"
                 ) -> bpy.types.Object:
    """Revolve (r, z) profile around the Z axis with bmesh.ops.spin; weld the seam."""
    bm = bmesh.new()
    verts = [bm.verts.new((max(r, 0.0), 0.0, z)) for r, z in profile]
    for a, b in zip(verts[:-1], verts[1:], strict=True):
        bm.edges.new((a, b))
    bmesh.ops.spin(bm, geom=list(bm.verts) + list(bm.edges), cent=(0, 0, 0), axis=(0, 0, 1),
                   angle=math.tau, steps=steps, use_merge=True, use_normal_flip=False)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for p in me.polygons:
        p.use_smooth = True
    return ob


def glossy(name: str, rgb, rough=0.22, coat=0.8, spec=0.6, sss: float = 0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Specular IOR Level"].default_value = spec
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.06
    if sss:
        p.inputs["Subsurface Weight"].default_value = sss
    return m


def apple_gradient_material(top, mid, bottom) -> bpy.types.Material:
    """Red body with warm yellow-green blush near the stem/bottom — object-space Z gradient."""
    m = glossy("apple_skin", mid, rough=0.28, coat=0.55, spec=0.5)
    nt = m.node_tree
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(coord.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (*bottom, 1)
    els[1].position, els[1].color = 0.92, (*top, 1)
    mid_e = els.new(0.30)
    mid_e.color = (*mid, 1)
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def recipe_fruit_round(ctx: dict) -> Built:
    """Apple-like fruit of revolution + stem + leaf. ``ctx['variant']``: apple | orange | tomato."""
    variant = ctx.get("variant", "apple")
    if variant == "apple":
        prof = [(0.00, 0.070), (0.11, 0.040), (0.24, 0.015), (0.36, 0.045), (0.45, 0.13),
                (0.50, 0.27), (0.51, 0.43), (0.485, 0.58), (0.43, 0.72), (0.345, 0.84),
                (0.245, 0.915), (0.15, 0.935), (0.07, 0.915), (0.00, 0.865)]
        mat = apple_gradient_material(top=(0.74, 0.010, 0.016), mid=(0.86, 0.016, 0.022),
                                      bottom=(0.90, 0.10, 0.025))
        face_z, stem = 0.50, True
    elif variant == "tomato":
        prof = [(0.0, 0.10), (0.22, 0.03), (0.42, 0.10), (0.52, 0.28), (0.53, 0.46), (0.47, 0.66),
                (0.33, 0.80), (0.14, 0.84), (0.0, 0.80)]
        mat = glossy("tomato", (0.85, 0.05, 0.03), 0.18, 0.9)
        face_z, stem = 0.46, True
    elif variant == "lemon":
        prof = [(0.0, 0.0), (0.035, 0.045), (0.20, 0.11), (0.40, 0.21), (0.50, 0.37), (0.50, 0.53),
                (0.40, 0.69), (0.20, 0.80), (0.035, 0.855), (0.0, 0.90)]      # pointed nubs top & bottom
        mat = glossy("lemon", (0.98, 0.78, 0.03), 0.40, 0.35)
        face_z, stem = 0.42, False
    else:  # orange
        prof = [(0.0, 0.03), (0.25, 0.0), (0.45, 0.10), (0.53, 0.34), (0.50, 0.62), (0.38, 0.85),
                (0.18, 0.96), (0.0, 0.98)]
        mat = glossy("orange", (1.0, 0.36, 0.02), 0.45, 0.25)
        face_z, stem = 0.50, False
    pts = catmull(prof, 7)
    body = spin_profile(pts, 72, "fruit")
    body.data.materials.append(mat)
    objs = [body]
    zmax = max(z for _, z in prof)
    if stem:
        # curved stem: bezier curve with round bevel
        cu = bpy.data.curves.new("stem", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth, cu.bevel_resolution = 0.028, 4
        sp = cu.splines.new("BEZIER")
        sp.bezier_points.add(2)
        co = [(0.0, 0.0, zmax - 0.10), (0.012, 0.0, zmax + 0.04), (0.075, 0.0, zmax + 0.16)]
        for bp, c in zip(sp.bezier_points, co, strict=True):
            bp.co = c
            bp.handle_left_type = bp.handle_right_type = "AUTO"
        stem_ob = bpy.data.objects.new("stem", cu)
        bpy.context.scene.collection.objects.link(stem_ob)
        stem_ob.data.materials.append(glossy("stem", (0.30, 0.17, 0.07), 0.5, 0.15, 0.3))
        objs.append(stem_ob)
        # leaf: pointed ellipse outline, solidified, tilted off the stem top
        n = 24
        outline = []
        for i in range(n + 1):
            t = i / n
            w = 0.115 * math.sin(math.pi * t) ** 0.85
            outline.append((0.02 + 0.30 * t, w))
        outline += [(0.02 + 0.30 * (1 - i / n), -0.115 * math.sin(math.pi * (1 - i / n)) ** 0.85)
                    for i in range(1, n)]
        me = bpy.data.meshes.new("leaf")
        me.from_pydata([(x, y, 0.0) for x, y in outline], [], [list(range(len(outline)))])
        leaf = bpy.data.objects.new("leaf", me)
        bpy.context.scene.collection.objects.link(leaf)
        bpy.context.view_layer.objects.active = leaf
        sol = leaf.modifiers.new("s", "SOLIDIFY")
        sol.thickness = 0.018
        bev = leaf.modifiers.new("b", "BEVEL")
        bev.width, bev.segments = 0.006, 2
        for md in (sol, bev):
            bpy.ops.object.modifier_apply(modifier=md.name)
        # bend the leaf: lift the free end (simple parabolic bend), then orient from the stem tip
        for v in leaf.data.vertices:
            v.co.z += 0.9 * (v.co.x - 0.02) ** 2
        for p in leaf.data.polygons:
            p.use_smooth = True
        leaf.location = (0.07, 0.0, zmax + 0.12)
        leaf.rotation_euler = (math.radians(8), math.radians(-18), math.radians(18))
        leaf.data.materials.append(glossy("leaf", (0.12, 0.55, 0.08), 0.35, 0.5, 0.5))
        objs.append(leaf)

    r_face = max(r for r, z in prof if abs(z - face_z) < 0.12)
    return Built(objects=objs, face=(0.0, -r_face, face_z), face_radius=r_face,
                 notes={"variant": variant})


def _cube(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    bv = o.modifiers.new("b", "BEVEL")
    bv.width, bv.segments = min(scale) * 0.22, 3
    bpy.ops.object.modifier_apply(modifier=bv.name)
    for p in o.data.polygons:
        p.use_smooth = True
    o.data.materials.append(mat)
    return o


def recipe_jelly(ctx: dict) -> Built:
    """Dessert jelly: fluted dome mould (lathe) on a plate."""
    prof = [(0.0, 0.07), (0.30, 0.07), (0.46, 0.11), (0.47, 0.22), (0.42, 0.42), (0.33, 0.62),
            (0.20, 0.78), (0.08, 0.86), (0.0, 0.88)]
    body = spin_profile(catmull(prof, 6), 72, "jelly")
    body.data.materials.append(glossy("jelly_red", (0.85, 0.03, 0.10), 0.08, 1.0, 0.9))
    plate = spin_profile(catmull([(0.0, 0.0), (0.55, 0.0), (0.62, 0.035), (0.0, 0.035)], 4), 48, "plate")
    plate.data.materials.append(glossy("plate", (0.96, 0.96, 0.98), 0.15, 0.8))
    return Built([body, plate], face=(0.0, -0.46, 0.45), face_radius=0.45)


def recipe_quilt(ctx: dict) -> Built:
    """Patchwork quilt panel: 4x3 stitched squares on a backing, bound edge."""
    cols = [glossy(f"q{i}", c, 0.55, 0.15, 0.3) for i, c in enumerate(
        [(0.92, 0.35, 0.30), (0.20, 0.62, 0.70), (0.98, 0.78, 0.18), (0.55, 0.32, 0.72), (0.35, 0.72, 0.40)])]
    back = glossy("quilt_back", (0.96, 0.93, 0.86), 0.7, 0.05, 0.2)
    objs = [_cube("backing", (0.0, 0.015, 0.40), (1.08, 0.05, 0.84), back)]
    n = 0
    for i in range(4):
        for j in range(3):
            objs.append(_cube(f"sq{n}", (-0.39 + i * 0.26, -0.02, 0.15 + j * 0.26),
                              (0.235, 0.05, 0.235), cols[(i + 2 * j) % 5]))
            n += 1
    return Built(objs, face=(0.0, -0.05, 0.42), face_radius=0.45)


def recipe_zipper(ctx: dict) -> Built:
    """Upright zipper: two cloth tapes, interlocking teeth, slider + pull tab."""
    tape = glossy("tape", (0.12, 0.40, 0.85), 0.6, 0.1, 0.3)
    metal = glossy("teeth", (0.92, 0.80, 0.30), 0.25, 0.6, 0.7)
    objs = [_cube("tapeL", (-0.21, 0.0, 0.5), (0.26, 0.05, 1.0), tape),
            _cube("tapeR", (0.21, 0.0, 0.5), (0.26, 0.05, 1.0), tape)]
    for i in range(18):
        z = 0.06 + i * 0.047
        objs.append(_cube(f"t{i}", ((-0.055 if i % 2 else 0.055), -0.03, z), (0.10, 0.045, 0.034), metal))
    objs.append(_cube("slider", (0.0, -0.05, 0.84), (0.22, 0.08, 0.15), metal))
    objs.append(_cube("pull", (0.0, -0.08, 0.68), (0.07, 0.03, 0.22), metal))
    return Built(objs, face=(0.0, -0.06, 0.55), face_radius=0.3)


RECIPES: dict[str, Callable[[dict], Built]] = {
    "fruit_round": recipe_fruit_round,
    "jelly": recipe_jelly,
    "quilt": recipe_quilt,
    "zipper": recipe_zipper,
}


def normalise(built: Built) -> tuple[float, Vector]:
    """Scale so the *body* is 1.0 BU tall and sits on z=0; returns (scale, bbox_centre_xy)."""
    bpy.context.view_layer.update()
    body = built.objects[0]
    zs = [(body.matrix_world @ Vector(c)).z for c in body.bound_box]
    h = max(zs) - min(zs)
    return 1.0 / h, Vector((0, 0, 0))
