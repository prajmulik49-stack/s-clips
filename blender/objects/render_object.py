"""Render a Lathe Kit object as a front still + 24-frame turntable (15° steps), sprite-sized.

blender -b -P blender/objects/render_object.py -- --word a_apple --recipe fruit_round \
        --variant apple --out assets/objects/a_apple

Output (sRGB 8-bit RGBA straight alpha): frame_00.png … frame_23.png, front.png (= frame_00),
meta.json {size, origin_px (floor contact, bottom-centre), height_px, step_deg, frames,
face:{head_px per frame, radius_px, yaw_deg}}. Resumable (skips existing frames).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import bpy  # noqa: E402
import common as C  # noqa: E402
import lathe_kit as LK  # noqa: E402
from mathutils import Vector  # noqa: E402

OBJ_PX = 700          # pixels per object height (stem included) at the object plane
CANVAS = (768, 800)   # w, h
FRAMES, STEP = 24, 15.0


def run(argv: list[str]) -> int:
    ap = C.parser("render object")
    ap.add_argument("--word", required=True)
    ap.add_argument("--recipe", default="fruit_round")
    ap.add_argument("--variant", default="apple")
    ap.add_argument("--svg", default="", help="cleaned SVG for recipe emoji_toy")
    ap.add_argument("--face-z", type=float, default=0.62)
    ap.add_argument("--glb", default="")
    ap.add_argument("--frames", type=int, default=FRAMES)
    args = ap.parse_args(argv)
    C.apply_look(args.look)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    sc = C.reset_scene(args.engine, args.samples)
    sc.view_settings.view_transform = "Standard"      # final-colour sprites
    sc.render.image_settings.color_depth = "8"
    C.light_rig(0.68)

    if args.recipe == "emoji_toy":
        import emoji_toy as ET
        built = ET.build({"svg": args.svg, "face_z": args.face_z})
    elif args.recipe == "glb":
        import glb_import as GI
        built = GI.build({"glb": args.glb, "face_z": args.face_z})
    else:
        built = LK.RECIPES[args.recipe]({"variant": args.variant})
    scale, _ = LK.normalise(built)
    # pivot empty at the base centre: turntable rotates this
    pivot = bpy.data.objects.new("pivot", None)
    sc.collection.objects.link(pivot)
    for o in built.objects:
        o.parent = pivot
    bpy.context.view_layer.update()
    zt = max((o.matrix_world @ Vector(c)).z for o in built.objects for c in o.bound_box)
    wx = max((o.matrix_world @ Vector(c)).x for o in built.objects for c in o.bound_box) * 2
    dim = max(zt, wx)                                  # largest dimension (wide toys like a car)
    pivot.scale = (1 / dim,) * 3                       # whole object (stem + leaf) = 1.0 BU tall
    bpy.context.view_layer.update()
    # Z-up scene: front of the object is −Y; camera sits at −Y looking +Y (slightly above).
    zmax = max((o.matrix_world @ Vector(c)).z for o in built.objects for c in o.bound_box)
    mid = Vector((0, 0, zmax / 2))
    cam_d = bpy.data.cameras.new("cam")
    cam_d.lens, cam_d.clip_start, cam_d.clip_end = 100, 0.1, 100
    dist = 8.0
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = CANVAS[0] / OBJ_PX * 100 / dist
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    cam.location = (0, -dist, mid.z + 0.18)
    cam.rotation_euler = (mid - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = CANVAS
    # lights are authored for the Y-up letter scene; re-aim them for this Z-up scene
    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            o.location = (o.location.x, -abs(o.location.z) - 1.0, abs(o.location.y) + 1.5)
            o.rotation_euler = (mid - o.location).to_track_quat("-Z", "Y").to_euler()

    meta = {"word": args.word, "recipe": args.recipe, "frames": args.frames, "step_deg": STEP,
            "size": list(CANVAS), "face": {"yaw_deg": [], "head_px": []}, "render_s": []}
    face_local = Vector(built.face)
    for i in range(args.frames):
        yaw = i * STEP
        pivot.rotation_euler = (0, 0, math.radians(yaw))
        bpy.context.view_layer.update()
        dest = out / f"frame_{i:02d}.png"
        if args.force or not dest.exists():
            meta["render_s"].append(round(C.render_to(dest), 3))
        if i == 0:
            o_px = C.project(cam, pivot.matrix_world @ Vector((0, 0, 0)), *CANVAS)
            top_px = C.project(cam, pivot.matrix_world @ Vector((0, 0, zt)), *CANVAS)  # pivot-local top
            meta["origin_px"] = [round(o_px[0], 2), round(o_px[1], 2)]
            meta["height_px"] = round((o_px[1] - top_px[1]) * dim / zt, 2)   # px of the LARGEST dimension
            meta["true_height_px"] = round(o_px[1] - top_px[1], 2)
            rim = C.project(cam, pivot.matrix_world @ Vector((built.face_radius, 0, face_local.z)), *CANVAS)
            ctr = C.project(cam, pivot.matrix_world @ Vector((0, 0, face_local.z)), *CANVAS)
            meta["face"]["radius_px"] = round(abs(rim[0] - ctr[0]), 2)
        head = C.project(cam, pivot.matrix_world @ face_local, *CANVAS)
        meta["face"]["yaw_deg"].append(yaw)
        meta["face"]["head_px"].append([round(head[0], 2), round(head[1], 2)])
    (out / "front.png").write_bytes((out / "frame_00.png").read_bytes())
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    C.log(f"object {args.word}: {args.frames} frames, height {meta['height_px']} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(C.script_args()))
