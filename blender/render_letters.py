"""Render extruded/bevelled white-plastic glyphs as light passes (spec §4.1).

blender -b -P blender/render_letters.py -- --jobs jobs.json --out assets/letters/_raw

Per job/view we render twice in linear light (Raw view transform, 16-bit PNG):
  * ``diff``  – specular OFF  → diffuse lighting only         (D = lum / albedo)
  * ``full``  – specular ON   → diffuse + spec + coat         (S = full − diff)
The Python packer (engine/assets/pack.py) turns these into R=D, G=S, A=alpha. Two combined renders
are used instead of render-pass compositing: identical result, no node-graph, robust in -b mode.

Resumable: a view whose raw outputs already exist is skipped; progress is appended to
``progress.jsonl`` after every render so an overnight job survives a restart.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402
import common as C  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

EXTRUDE_HALF = 0.10     # half-depth (BU = cap units): total slab ≈ 0.20 cap (ref: 15–20 %)
BEVEL = 0.022           # round curve-bevel depth (spec §4.1: 0.02·cap). Larger values make
                        # razor-sharp concave notches self-intersect (a spike under Nunito 'a')
BEVEL_SEGMENTS = 4
VIEWS = {"front": 0.0, "yaw-15": -15.0, "yaw+15": 15.0}


def clear_objects() -> None:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.curves):
        bpy.data.curves.remove(c)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)
    for cam in list(bpy.data.cameras):
        bpy.data.cameras.remove(cam)


def calibrate_size(font: bpy.types.VectorFont) -> float:
    """Text size that makes the font's cap height ('H') exactly 1.0 BU."""
    cu = bpy.data.curves.new("cal", "FONT")
    cu.body, cu.font, cu.size = "H", font, 1.0
    ob = bpy.data.objects.new("cal", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    h = ob.dimensions.y
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    return 1.0 / h


def build_glyph(font, size: float, glyph: str, x_height: float, cx: float,
                mat: bpy.types.Material, bounds: tuple | None = None) -> bpy.types.Object:
    cu = bpy.data.curves.new("txt", "FONT")
    cu.body, cu.font, cu.size = glyph, font, size
    cu.extrude, cu.bevel_depth, cu.bevel_resolution = EXTRUDE_HALF, BEVEL, BEVEL_SEGMENTS
    cu.resolution_u = 12
    cu.align_x, cu.align_y = "LEFT", "BOTTOM_BASELINE"
    ob = bpy.data.objects.new("glyph", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    ob = bpy.context.view_layer.objects.active

    if glyph in "ij":  # the eyes replace the dot (spec §4.2): drop loose parts above the x-height
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")
        parts = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        keep = []
        for o in parts:
            lo = min((o.matrix_world @ Vector(v)).y for v in o.bound_box)
            if lo > x_height * 1.02:
                bpy.data.objects.remove(o, do_unlink=True)
            else:
                keep.append(o)
        bpy.ops.object.select_all(action="DESELECT")
        for o in keep:
            o.select_set(True)
        bpy.context.view_layer.objects.active = keep[0]
        if len(keep) > 1:
            bpy.ops.object.join()
        ob = bpy.context.view_layer.objects.active

    ob.data.transform(Matrix.Translation((-cx, 0, 0)))          # centre x on the glyph bbox
    if bounds:  # trim bevel spikes that poke outside the true silhouette (+ bevel margin)
        x0, x1, y0, y1 = bounds
        m = BEVEL * 1.05
        for v in ob.data.vertices:
            v.co.x = min(max(v.co.x, x0 - cx - m), x1 - cx + m)
            v.co.y = min(max(v.co.y, y0 - m), y1 + m)
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    if hasattr(bpy.ops.object, "shade_smooth_by_angle"):
        ob.select_set(True)
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38))
    return ob


def run(argv: list[str]) -> int:
    ap = C.parser("render letters")
    ap.add_argument("--jobs", required=True)
    args = ap.parse_args(argv)
    C.apply_look(args.look)
    jobs = C.read_json(args.jobs)["jobs"]
    out = Path(args.out)
    sc = C.reset_scene(args.engine, args.samples)
    C.light_rig()
    mat = C.toy_material()
    font_cache: dict[str, tuple] = {}
    prog = out / "progress.jsonl"
    done = 0
    for job in jobs:
        gdir = out / job["font_id"] / job["dir"]
        gdir.mkdir(parents=True, exist_ok=True)
        todo = [v for v in job["views"]
                if args.force or not ((gdir / f"{v}_full.png").exists()
                                      and (gdir / f"{v}_diff.png").exists()
                                      and (gdir / f"{v}_cam.json").exists())]
        if not todo:
            continue
        if job["font_path"] not in font_cache:
            f = bpy.data.fonts.load(str(Path(job["font_path"]).resolve()))
            font_cache[job["font_path"]] = (f, calibrate_size(f))
        font, size = font_cache[job["font_path"]]
        g = job["geom"]
        ob = build_glyph(font, size, job["glyph"], g["x_height"], (g["xmin"] + g["xmax"]) / 2, mat,
                         (g["xmin"], g["xmax"], g["ymin"], g["ymax"]))
        bpy.context.view_layer.update()
        zf = max(v.co.z for v in ob.data.vertices)          # front face of the slab
        cy = (g["ymin"] + g["ymax"]) / 2
        cx0 = (g["xmin"] + g["xmax"]) / 2
        ax, ay = job["anchor"]["x"] - cx0, job["anchor"]["y"]
        for view in todo:
            ob.rotation_euler = (0, math.radians(VIEWS[view]), 0)
            bpy.context.view_layer.update()
            cam = C.make_camera(Vector((0, cy, 0)), C.CANVAS, C.CANVAS)
            bpy.context.view_layer.update()
            W = ob.matrix_world
            o_px = C.project(cam, W @ Vector((0, 0, 0)), C.CANVAS, C.CANVAS)
            h_px = C.project(cam, W @ Vector((ax, ay, zf)), C.CANVAS, C.CANVAS)
            h_up = C.project(cam, W @ Vector((ax, ay + 1.0, zf)), C.CANVAS, C.CANVAS)
            cap_px = math.hypot(h_up[0] - h_px[0], h_up[1] - h_px[1])
            C.set_spec(mat, False)
            t1 = C.render_to(gdir / f"{view}_diff.png")
            C.set_spec(mat, True)
            t2 = C.render_to(gdir / f"{view}_full.png")
            (gdir / f"{view}_cam.json").write_text(json.dumps({
                "canvas": [C.CANVAS, C.CANVAS], "origin_px": o_px, "head_px": h_px,
                "cap_px_at_head": cap_px, "depth": 2 * zf, "view": view,
                "yaw_deg": VIEWS[view], "anchor_cap": [ax, ay], "engine": args.engine,
                "samples": args.samples, "render_s": [round(t1, 3), round(t2, 3)],
            }))
            with open(prog, "a", encoding="utf-8") as pf:
                pf.write(json.dumps({"font": job["font_id"], "glyph": job["glyph"], "view": view,
                                     "render_s": round(t1 + t2, 3)}) + "\n")
            C.log(f"{job['font_id']}/{job['glyph']}/{view}: {t1 + t2:.2f}s")
            bpy.data.objects.remove(cam, do_unlink=True)
            done += 1
        bpy.data.objects.remove(ob, do_unlink=True)
        for m in list(bpy.data.meshes):
            if m.users == 0:
                bpy.data.meshes.remove(m)
        for c in list(bpy.data.curves):
            if c.users == 0:
                bpy.data.curves.remove(c)
    C.log(f"rendered {done} views")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(C.script_args()))
