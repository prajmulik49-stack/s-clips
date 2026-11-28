"""Googly-eye and mouth sprites (spec §4.3, §1.4).

blender -b -P blender/render_eyes.py -- --out assets/eyes

Outputs (sRGB 8-bit RGBA, transparent background, resumable):
  eye_white.png           glossy white sphere, no pupil        } compositor layers these with a
  pupil.png               black glossy pupil                    } spring-driven pupil offset
  grid_{lid}_{ix}{iy}.png pupil on a 5×5 direction grid × lid ∈ {open, half}  (pre-composed)
  closed.png              lids shut: white sphere + black line
  mouth_{smile,open_small,open_wide,o}.png
  meta.json               pixel sizes the compositor needs
Eye sphere radius = 1 BU, canvas 192 px, ortho → eye diameter ≈ 174.5 px, pupil = 0.45·eye.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402
import common as C  # noqa: E402
from mathutils import Vector  # noqa: E402

CANVAS = 192
ORTHO = 2.2
PX_PER_BU = CANVAS / ORTHO
PUPIL_R = 0.45
GRID = [-1.0, -0.5, 0.0, 0.5, 1.0]
MAX_OFF = 1.0 - PUPIL_R - 0.04          # pupil stays inside the white
LID_HALF_H = 0.10


def setup(engine: str, samples: int) -> None:
    sc = C.reset_scene(engine, samples)
    sc.view_settings.view_transform = "Standard"      # final-colour sprites (not light passes)
    sc.render.image_settings.color_depth = "8"
    C.white_world(0.75)
    C.add_area("key", (-2.2, 3.0, 4.0), 260, 2.5, target=(0, 0, 0))
    C.add_area("fill", (3.0, -0.5, 3.0), 70, 3.0, target=(0, 0, 0))
    cam_d = bpy.data.cameras.new("c")
    cam_d.type, cam_d.ortho_scale = "ORTHO", ORTHO
    cam = bpy.data.objects.new("c", cam_d)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (0, 0, 10)
    bpy.context.scene.camera = cam
    sc.render.resolution_x = sc.render.resolution_y = CANVAS


def mat(name: str, color, rough: float, coat: float = 1.0, spec: float = 0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Specular IOR Level"].default_value = spec
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.05
    return m


def sphere(name, r, loc=(0, 0, 0), scale=(1, 1, 1), material=None, seg=64):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=seg, ring_count=seg // 2, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = scale
    bpy.ops.object.shade_smooth()
    if material:
        ob.data.materials.append(material)
    return ob


def clear(*objs) -> None:
    for o in objs:
        if o and o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)


def make_pupil(ix: float, iy: float, m) -> bpy.types.Object:
    off = Vector((ix * MAX_OFF, iy * MAX_OFF, 0))
    z = math.sqrt(max(1.0 - off.x**2 - off.y**2, 0.05))
    n = Vector((off.x, off.y, z)).normalized()
    ob = sphere("pupil", PUPIL_R, loc=tuple(n * 0.985), scale=(1, 1, 0.08), material=m, seg=48)
    ob.rotation_euler = n.to_track_quat("Z", "Y").to_euler()
    return ob


def make_lid(h: float, m_white, m_black) -> list[bpy.types.Object]:
    """Spherical cap of the eye above y=h (white) + a thin black line along its lower edge."""
    R_LID = 1.05
    cap = sphere("lid", R_LID, material=m_white, seg=64)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, h + 1.5, 0))
    cutter = bpy.context.active_object
    cutter.scale = (4, 3, 4)
    bm = cap.modifiers.new("cut", "BOOLEAN")
    bm.operation, bm.object, bm.solver = "INTERSECT", cutter, "EXACT"
    bpy.context.view_layer.objects.active = cap
    bpy.ops.object.modifier_apply(modifier=bm.name)
    clear(cutter)
    half = math.sqrt(max(R_LID**2 - h**2, 0.01))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, h, R_LID))   # in front of the lid, ortho view
    line = bpy.context.active_object
    line.scale = (2 * half * 0.985, 0.085, 0.12)
    line.data.materials.append(m_black)
    return [cap, line]


def save(name: str, out: Path, force: bool) -> bool:
    dest = out / f"{name}.png"
    if dest.exists() and not force:
        return False
    C.render_to(dest)
    return True


def eyes(out: Path, force: bool) -> dict:
    sclera = mat("sclera", (0.95, 0.95, 0.95), 0.18, 1.0, 0.5)
    black = mat("black", (0.004, 0.004, 0.004), 0.22, 0.25, 0.35)
    n = 0
    white = sphere("eye", 1.0, material=sclera)
    n += save("eye_white", out, force)
    # standalone pupil: a full sphere seen head-on (white sphere hidden for this one render)
    white.hide_render = True
    pup = sphere("pupil", PUPIL_R, material=black, seg=48)
    n += save("pupil", out, force)
    clear(pup)
    white.hide_render = False
    for lid, h in (("open", None), ("half", LID_HALF_H)):
        for ix, gx in enumerate(GRID):
            for iy, gy in enumerate(GRID):
                name = f"grid_{lid}_{ix}{iy}"
                if (out / f"{name}.png").exists() and not force:
                    continue
                pu = make_pupil(gx, -gy, black)           # gy>0 = look up (image y flips)
                extra = make_lid(h, sclera, black) if h is not None else []
                n += save(name, out, force)
                clear(pu, *extra)
    extra = make_lid(-0.02, sclera, black)               # closed: no pupil, lid line across
    n += save("closed", out, force)
    clear(*extra, white)
    return {"rendered": int(n)}


def mouth_mesh(kind: str, m_black, m_tongue) -> list[bpy.types.Object]:
    objs: list[bpy.types.Object] = []

    def poly(points, material, z=0.0, depth=0.05):
        me = bpy.data.meshes.new("m")
        me.from_pydata([(x, y, 0) for x, y in points], [], [list(range(len(points)))])
        ob = bpy.data.objects.new("mouth", me)
        bpy.context.scene.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob
        ob.location.z = z
        sol = ob.modifiers.new("s", "SOLIDIFY")
        sol.thickness = depth
        bv = ob.modifiers.new("b", "BEVEL")
        bv.width, bv.segments = 0.012, 3
        for modifier in (sol, bv):
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        for p in ob.data.polygons:
            p.use_smooth = True
        ob.data.materials.append(material)
        objs.append(ob)
        return ob

    def arc(cx, cy, rx, ry, a0, a1, n=40):
        return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                 cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]

    if kind == "smile":       # crescent with pointed tips: two parabolic sags sharing endpoints
        xs = [-1 + 2 * i / 40 for i in range(41)]
        outer = [(x, 0.25 - 0.58 * (1 - x * x)) for x in xs]
        inner = [(x, 0.25 - 0.30 * (1 - x * x)) for x in reversed(xs[1:-1])]
        poly(outer + inner, m_black)
    elif kind.startswith("open"):                       # D-shaped open smile + tongue
        depth_y = 0.55 if kind == "open_small" else 0.95
        poly(arc(0, 0.25, 1.0, depth_y, 0, -180, 48), m_black)   # polygon closes along the top
        poly(arc(0, 0.25 - depth_y * 0.62, 0.62, depth_y * 0.36, 0, 360, 36), m_tongue, z=0.045)
    elif kind == "o":
        poly(arc(0, 0, 0.62, 0.80, 0, 360, 48), m_black)
        poly(arc(0, -0.28, 0.40, 0.30, 0, 360, 32), m_tongue, z=0.045)
    return objs


def mouths(out: Path, force: bool) -> dict:
    black = mat("mblack", (0.004, 0.004, 0.004), 0.25, 0.2, 0.3)
    tongue = mat("tongue", (0.85, 0.12, 0.14), 0.3, 0.4, 0.5)
    sc = bpy.context.scene
    n = 0
    for kind in ("smile", "open_small", "open_wide", "o"):
        if (out / f"mouth_{kind}.png").exists() and not force:
            continue
        objs = mouth_mesh(kind, black, tongue)
        sc.camera.data.ortho_scale = 2.6
        sc.render.resolution_x, sc.render.resolution_y = CANVAS, CANVAS
        n += save(f"mouth_{kind}", out, force)
        clear(*objs)
    sc.camera.data.ortho_scale = ORTHO
    return {"mouth_rendered": int(n)}


def run(argv: list[str]) -> int:
    ap = C.parser("render eyes")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup(args.engine, max(args.samples, 64))
    info = {}
    info.update(eyes(out, args.force))
    info.update(mouths(out, args.force))
    meta = {
        "canvas": CANVAS, "ortho_scale": ORTHO, "px_per_bu": PX_PER_BU,
        "eye_diameter_px": 2 * PX_PER_BU, "pupil_diameter_px": 2 * PUPIL_R * PX_PER_BU,
        "pupil_max_offset_px": MAX_OFF * PX_PER_BU, "pupil_ratio": PUPIL_R,
        "grid": GRID, "lids": ["open", "half", "closed"],
        "mouths": {"smile": 1.0, "open_small": 1.0, "open_wide": 1.0, "o": 0.62},
        "mouth_ortho_scale": 2.6,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    C.log("eyes done", info)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(C.script_args()))
