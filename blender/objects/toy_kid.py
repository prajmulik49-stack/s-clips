"""Toy-puppet kids (derived spec §15.1). Body parts rendered ONCE, sprite-sized, as light passes + ID.

blender -b -P blender/objects/toy_kid.py -- --out assets/kids [--proportions chibi,kid,tall]

For every proportion and part we write (linear, 16-bit-friendly raw passes; packed later by
engine/assets/kids.py):  <part>_diff.png (specular off), <part>_full.png (specular on) and
<part>_id.png (flat 8-bit ID: 1 skin, 2 hair, 3 top, 4 bottom, 5 shoes, 6 accessory/glove),
plus meta.json with each part's joint pivot and tip in pixels.

Orthographic front view, Z up, front toward −Y; 300 px per BU. Resumable (skips finished parts).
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

K = 300.0                       # px per BU
CANVAS = 800
ID = {"skin": 1, "hair": 2, "top": 3, "bottom": 4, "shoes": 5, "acc": 6}
PROPS = {   # head radius, torso (h, half-width), arm (upper, lower, r), leg (thigh, shin, r)
    "chibi": dict(head=0.55, th=0.62, tw=0.24, arm=(0.20, 0.22, 0.075), leg=(0.22, 0.24, 0.095)),
    "kid": dict(head=0.42, th=0.78, tw=0.22, arm=(0.26, 0.28, 0.070), leg=(0.34, 0.34, 0.085)),
    "tall": dict(head=0.34, th=0.92, tw=0.20, arm=(0.32, 0.34, 0.065), leg=(0.44, 0.44, 0.078)),
}
HAIR_STYLES = ["short", "bob", "ponytail", "pigtails", "afro", "spiky"]


def mk(ob: bpy.types.Object, ident: int, mat) -> bpy.types.Object:
    ob["abc_id"] = ident
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def sphere(name, r, loc=(0, 0, 0), scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=40, ring_count=20, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    return o


def capsule(name, r, length, loc=(0, 0, 0), depth=1.0, hang=True):
    """Capsule with its TOP at loc (hang=True: extends down −Z) via a lathe profile."""
    n = 8
    prof = [(0.0, 0.0)]
    for i in range(1, n + 1):
        a = math.pi / 2 * i / n
        prof.append((r * math.sin(a), r - r * math.cos(a)))
    prof.append((r, r + max(length - 2 * r, 0.0)))
    for i in range(1, n + 1):
        a = math.pi / 2 * i / n
        prof.append((r * math.cos(a), r + max(length - 2 * r, 0.0) + r * math.sin(a)))
    o = LK.spin_profile([(x, -z if hang else z) for x, z in prof][::-1] if hang else prof, 40, name)
    o.scale = (1.0, depth, 1.0)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.transform_apply(scale=True)
    o.location = loc
    return o


def dome(name, R, z_cut, loc, scale=(1.0, 1.0, 1.0)):
    """Open spherical cap (z >= z_cut) — hugs the top of the head and leaves the face uncovered."""
    phi0 = math.asin(max(min(z_cut / R, 0.98), -0.98))
    pts = []
    for i in range(0, 25):
        phi = phi0 + (math.pi / 2 - phi0) * i / 24
        pts.append((R * math.cos(phi), R * math.sin(phi)))
    o = LK.spin_profile(pts, 48, name)
    o.scale = scale
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.transform_apply(scale=True)
    o.location = loc
    return o


def box(name, size, loc, bevel=0.03):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    bv = o.modifiers.new("b", "BEVEL")
    bv.width, bv.segments = bevel, 4
    bpy.ops.object.modifier_apply(modifier=bv.name)
    return o


# ───────────────────────── part builders: return (objects, center, pivot, tip, extra) ─────────────────────────
def b_head(p, mat):
    r = p["head"]
    objs = [mk(sphere("skull", r, scale=(1.0, 0.92, 1.04)), ID["skin"], mat),
            mk(sphere("earL", r * 0.19, (-r * 0.97, 0, 0.0), (0.6, 1, 1)), ID["skin"], mat),
            mk(sphere("earR", r * 0.19, (r * 0.97, 0, 0.0), (0.6, 1, 1)), ID["skin"], mat),
            mk(sphere("nose", r * 0.12, (0, -r * 0.90, -r * 0.12)), ID["skin"], mat)]
    for o in objs:
        o.location.z += r                        # neck at z=0; head centre at z=r
    return objs, (0, r), (0, 0), (0, 2 * r), {"face_center": (0, r * 1.06), "eye_d": r * 0.42,
                                               "head_center": (0, r), "r": r}


def b_torso(p, mat):
    h, w = p["th"], p["tw"]
    top = mk(capsule("shirt", w, h * 0.74, (0, 0, h), depth=0.72), ID["top"], mat)
    shorts = mk(capsule("shorts", w * 1.04, h * 0.46, (0, 0, h * 0.44), depth=0.74), ID["bottom"], mat)
    belt = mk(box("belt", (w * 2.05, w * 1.45, h * 0.07), (0, 0, h * 0.44), 0.02), ID["acc"], mat)
    # pivot = pelvis (bottom centre) ; tip = neck (top centre)
    return [top, shorts, belt], (0, h / 2), (0, 0), (0, h), {"shoulder": (w * 0.92, h * 0.88),
                                                             "hip": (w * 0.50, h * 0.04)}


def b_upper_arm(p, mat):
    ua, _, r = p["arm"]
    o = mk(capsule("sleeve", r * 1.18, ua + r, (0, 0, r), depth=1.0), ID["top"], mat)
    return [o], (0, ua / 2), (0, 0), (0, -ua), {}


def b_forearm(p, mat, glove=False):
    _, la, r = p["arm"]
    arm = mk(capsule("fore", r, la, (0, 0, 0)), ID["acc"] if glove else ID["skin"], mat)
    hand = mk(sphere("hand", r * 1.55, (0, 0, -la)), ID["acc"] if glove else ID["skin"], mat)
    return [arm, hand], (0, -la / 2), (0, 0), (0, -la), {}


def b_thigh(p, mat):
    lt, _, r = p["leg"]
    o = mk(capsule("thigh", r * 1.12, lt + r * 0.6, (0, 0, r * 0.6), depth=1.0), ID["bottom"], mat)
    return [o], (0, -lt / 2), (0, 0), (0, -lt), {}


def b_shin_shoe(p, mat):
    _, ls, r = p["leg"]
    leg = mk(capsule("shin", r, ls, (0, 0, 0)), ID["skin"], mat)
    sock = mk(capsule("sock", r * 1.08, ls * 0.28, (0, 0, -ls * 0.62)), ID["acc"], mat)
    shoe = mk(sphere("shoe", r * 1.75, (0, -r * 0.7, -ls - r * 0.2), (1.0, 1.55, 0.72)), ID["shoes"], mat)
    return [leg, sock, shoe], (0, -ls / 2), (0, 0), (0, -ls), {}


def b_leg_boot(p, mat):
    """Letter leg: slim capsule in glove colour + chunky boot (same parts family)."""
    _, ls, r = p["leg"]
    leg = mk(capsule("lleg", r * 0.8, ls * 0.8, (0, 0, 0)), ID["acc"], mat)
    boot = mk(sphere("boot", r * 2.0, (0, -r * 0.8, -ls * 0.8 - r * 0.1), (1.0, 1.5, 0.75)), ID["shoes"], mat)
    return [leg, boot], (0, -ls / 2), (0, 0), (0, -ls * 0.8), {}


def b_hair(p, mat, style: str, back: bool):
    r = p["head"]
    z0 = r                                                         # head centre z
    objs = []

    def S(name, rr, loc, sc):
        return mk(sphere(name, rr, (loc[0], loc[1], loc[2] + z0), sc), ID["hair"], mat)

    if not back:
        # cap shell: upper sphere shell hugging the skull, open at the face
        objs.append(mk(dome("shell", r * 1.09, r * 0.30, (0, r * 0.10, z0), (1.0, 0.95, 0.96)), ID["hair"], mat))
        if style == "short":
            objs.append(S("fringe", r * 0.62, (r * 0.10, -r * 0.55, r * 0.62), (1.35, 0.55, 0.50)))
        elif style == "bob":
            objs += [S("sideL", r * 0.42, (-r * 0.98, -r * 0.05, -r * 0.20), (0.55, 0.9, 1.5)),
                     S("sideR", r * 0.42, (r * 0.98, -r * 0.05, -r * 0.20), (0.55, 0.9, 1.5)),
                     S("fringe", r * 0.62, (0, -r * 0.55, r * 0.60), (1.4, 0.5, 0.45))]
        elif style in ("ponytail", "pigtails"):
            objs.append(S("fringe", r * 0.60, (-r * 0.15, -r * 0.55, r * 0.62), (1.3, 0.5, 0.48)))
        elif style == "afro":
            objs.append(S("fringe", r * 0.70, (0, -r * 0.45, r * 0.70), (1.5, 0.6, 0.5)))
        elif style == "spiky":
            for i in range(7):
                a = math.radians(-70 + i * 23.3)
                bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=r * 0.17, radius2=0.0, depth=r * 0.55,
                                                location=(math.sin(a) * r * 1.05, r * 0.05,
                                                          z0 + math.cos(a) * r * 1.12))
                c = bpy.context.active_object
                c.rotation_euler = (0, a, 0)
                mk(c, ID["hair"], mat)
                objs.append(c)
    else:
        if style == "bob":
            objs.append(S("back", r * 1.12, (0, r * 0.35, -r * 0.18), (1.12, 0.7, 1.05)))
        elif style == "ponytail":
            objs.append(S("tie", r * 0.16, (r * 0.78, r * 0.45, r * 0.55), (1, 1, 1)))
            objs.append(mk(capsule("tail", r * 0.24, r * 1.35, (r * 0.78 + r * 0.05, r * 0.45, z0 + r * 0.55)),
                           ID["hair"], mat))
        elif style == "pigtails":
            for sgn in (-1, 1):
                objs.append(S(f"ball{sgn}", r * 0.34, (sgn * r * 1.15, r * 0.10, r * 0.15), (1, 1, 1)))
                objs.append(mk(capsule(f"pt{sgn}", r * 0.16, r * 0.95, (sgn * r * 1.15, r * 0.10, z0 + r * 0.05)),
                               ID["hair"], mat))
        elif style == "afro":
            objs.append(S("puff", r * 1.42, (0, r * 0.22, r * 0.22), (1.0, 0.8, 1.0)))
        else:
            objs.append(S("nape", r * 0.9, (0, r * 0.5, 0.0), (1.0, 0.5, 1.0)))
    return objs, (0, r), (0, 0), (0, 2 * r), {}


def b_acc(p, mat, kind: str):
    r = p["head"]
    z0 = r
    objs = []
    if kind == "glasses":
        for sgn in (-1, 1):
            bpy.ops.mesh.primitive_torus_add(major_radius=r * 0.30, minor_radius=r * 0.045, major_segments=32,
                                             minor_segments=12, location=(sgn * r * 0.36, -r * 0.93, z0 + r * 0.10),
                                             rotation=(math.radians(90), 0, 0))
            objs.append(mk(bpy.context.active_object, ID["acc"], mat))
        objs.append(mk(box("bridge", (r * 0.16, r * 0.05, r * 0.05), (0, -r * 0.93, z0 + r * 0.12), 0.01),
                       ID["acc"], mat))
    elif kind == "cap":
        objs.append(mk(dome("cap", r * 1.14, r * 0.34, (0, r * 0.04, z0), (1.0, 0.98, 1.0)), ID["acc"], mat))
        objs.append(mk(sphere("brim", r * 0.80, (0, -r * 0.72, z0 + r * 0.36), (1.05, 0.80, 0.10)), ID["acc"], mat))
    elif kind == "bow":
        for sgn in (-1, 1):
            bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=r * 0.26, radius2=0.0, depth=r * 0.55,
                                            location=(sgn * r * 0.30, -r * 0.30, z0 + r * 1.12))
            c = bpy.context.active_object
            c.rotation_euler = (0, math.radians(sgn * 90), 0)
            objs.append(mk(c, ID["acc"], mat))
        objs.append(mk(sphere("knot", r * 0.13, (0, -r * 0.30, z0 + r * 1.12)), ID["acc"], mat))
    elif kind == "backpack":
        tw = p["tw"]
        objs.append(mk(box("pack", (tw * 1.5, tw * 0.9, p["th"] * 0.55), (0, tw * 1.0, p["th"] * 0.55), 0.07),
                       ID["acc"], mat))
        return objs, (0, p["th"] * 0.55), (0, 0), (0, p["th"]), {}
    return objs, (0, r), (0, 0), (0, 2 * r), {}


def parts_for(prop: str) -> list[tuple[str, callable]]:
    p = PROPS[prop]
    parts = [("head", lambda m: b_head(p, m)), ("torso", lambda m: b_torso(p, m)),
             ("upper_arm", lambda m: b_upper_arm(p, m)), ("forearm", lambda m: b_forearm(p, m)),
             ("forearm_glove", lambda m: b_forearm(p, m, True)), ("thigh", lambda m: b_thigh(p, m)),
             ("shin_shoe", lambda m: b_shin_shoe(p, m)), ("leg_boot", lambda m: b_leg_boot(p, m))]
    for s in HAIR_STYLES:
        parts.append((f"hair_front_{s}", lambda m, s=s: b_hair(p, m, s, False)))
        if s != "short" and s != "spiky":
            parts.append((f"hair_back_{s}", lambda m, s=s: b_hair(p, m, s, True)))
    for k in ("glasses", "cap", "bow", "backpack"):
        parts.append((f"acc_{k}", lambda m, k=k: b_acc(p, m, k)))
    return parts


# ───────────────────────── rendering ─────────────────────────
def setup_scene(engine: str, samples: int):
    sc = C.reset_scene(engine, samples)
    sc.render.dither_intensity = 0.0                 # dithering noise would corrupt the flat ID pass
    C.light_rig(0.75)
    for o in list(bpy.data.objects):             # lights were authored for the letter scene: re-aim (front, Z up)
        if o.type == "LIGHT":
            o.location = (o.location.x * 0.8, -abs(o.location.z) - 1.0, abs(o.location.y) + 1.5)
            o.rotation_euler = (Vector((0, 0, 0.6)) - o.location).to_track_quat("-Z", "Y").to_euler()
    cam_d = bpy.data.cameras.new("cam")
    cam_d.type, cam_d.ortho_scale = "ORTHO", CANVAS / K
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.resolution_x = sc.render.resolution_y = CANVAS
    return sc, cam


def emission_mat(value: float):
    m = bpy.data.materials.new(f"id{value:.3f}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (value, value, value, 1)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def run(argv: list[str]) -> int:
    ap = C.parser("render toy kids")
    ap.add_argument("--proportions", default="chibi,kid,tall")
    args = ap.parse_args(argv)
    C.apply_look(args.look)
    out = Path(args.out).resolve()
    sc, cam = setup_scene(args.engine, args.samples)
    white = C.toy_material("kid_white")
    id_mats = {i: emission_mat(i / 255.0) for i in ID.values()}
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {"k": K, "canvas": CANVAS,
                                                                               "props": {}}
    for prop in args.proportions.split(","):
        pm = meta["props"].setdefault(prop, {"params": {k: v for k, v in PROPS[prop].items()}, "parts": {}})
        for name, builder in parts_for(prop):
            raw = out / "_raw" / prop
            if not args.force and (raw / f"{name}_id.png").exists() and name in pm["parts"]:
                continue
            for o in list(bpy.data.objects):
                if o.type == "MESH":
                    bpy.data.objects.remove(o, do_unlink=True)
            objs, center, pivot, tip, extra = builder(white)
            objs = [o for o in objs if o.name in bpy.data.objects]
            cam.location = (center[0], -20, center[1])
            cam.rotation_euler = (math.radians(90), 0, 0)
            bpy.context.view_layer.update()
            C.set_spec(white, False)
            C.render_to(raw / f"{name}_diff.png")
            C.set_spec(white, True)
            C.render_to(raw / f"{name}_full.png")
            # ID pass: flat emission, no antialiasing so IDs never blend
            saved = [(o, o.data.materials[0]) for o in objs]
            for o in objs:
                o.data.materials[0] = id_mats[int(o["abc_id"])]
            fmt = (sc.render.image_settings.color_depth, sc.render.filter_size, sc.eevee.taa_render_samples)
            sc.render.image_settings.color_depth = "8"
            sc.render.filter_size = 0.0
            sc.eevee.taa_render_samples = 1
            C.render_to(raw / f"{name}_id.png")
            sc.render.image_settings.color_depth, sc.render.filter_size, sc.eevee.taa_render_samples = fmt
            for o, m in saved:
                o.data.materials[0] = m

            def px(v):
                return [CANVAS / 2 + (v[0] - center[0]) * K, CANVAS / 2 - (v[1] - center[1]) * K]
            ent = {"pivot": px(pivot), "tip": px(tip)}
            for k, v in extra.items():
                ent[k] = px(v) if isinstance(v, tuple) else v * K
            pm["parts"][name] = ent
            C.log(f"{prop}/{name}")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(C.script_args()))
