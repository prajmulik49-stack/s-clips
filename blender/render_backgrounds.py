"""High-key stage plates (spec §1.3, §4.5): soft gradient sky with defocused clouds + a glossy
white floor receding to a hazy horizon. Static telephoto camera slightly above the floor.

blender -b -P blender/render_backgrounds.py -- --catalog backgrounds.json --out assets/backgrounds

``backgrounds.json`` = {"backgrounds":[{"id","sky_top","sky_bottom","floor_tint","mood"}, ...]}
Layout contract with the compositor: the horizon sits at ~0.50 H, letters' baseline at 0.82 H.
Resumable (skips existing plates). 1920×1080 sRGB PNG.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402
import common as C  # noqa: E402

W, H = 1920, 1080


def lin(hexstr: str) -> tuple[float, float, float, float]:
    h = hexstr.lstrip("#")
    v = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    return (f(v[0]), f(v[1]), f(v[2]), 1.0)


def build_world(bg: dict, seed: float) -> None:
    w = bpy.data.worlds.new("sky")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    # gradient: horizon (bottom colour) → zenith (top colour)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.50
    ramp.color_ramp.elements[0].color = lin(bg["sky_bottom"])
    ramp.color_ramp.elements[1].position = 0.92
    ramp.color_ramp.elements[1].color = lin(bg["sky_top"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    # soft defocused clouds: low-frequency noise stretched horizontally, only above the horizon
    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.inputs["Scale"].default_value = (1.6, 1.6, 4.0)
    mapn.inputs["Location"].default_value = (seed * 7.3, seed * 3.1, 0)
    nt.links.new(coord.outputs["Generated"], mapn.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.2
    noise.inputs["Detail"].default_value = 3.0
    noise.inputs["Roughness"].default_value = 0.55
    nt.links.new(mapn.outputs["Vector"], noise.inputs["Vector"])
    cl = nt.nodes.new("ShaderNodeMapRange")
    cl.inputs["From Min"].default_value, cl.inputs["From Max"].default_value = 0.45, 0.78
    cl.inputs["To Min"].default_value, cl.inputs["To Max"].default_value = 0.0, 0.16   # ref stage is nearly featureless
    nt.links.new(noise.outputs["Fac"], cl.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (1, 1, 1, 1)
    nt.links.new(cl.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    bgn = nt.nodes.new("ShaderNodeBackground")
    bgn.inputs["Strength"].default_value = 1.0
    nt.links.new(mix.outputs["Result"], bgn.inputs["Color"])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bgn.outputs["Background"], out.inputs["Surface"])
    bpy.context.scene.world = w


def build_floor(tint: str) -> None:
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
    fl = bpy.context.active_object
    m = bpy.data.materials.new("floor")
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = lin(tint)
    p.inputs["Roughness"].default_value = 0.10
    p.inputs["Specular IOR Level"].default_value = 0.8
    p.inputs["Coat Weight"].default_value = 0.6
    p.inputs["Coat Roughness"].default_value = 0.05
    fl.data.materials.append(m)


def run(argv: list[str]) -> int:
    ap = C.parser("render backgrounds")
    ap.add_argument("--catalog", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bgs = C.read_json(args.catalog)["backgrounds"]
    n = 0
    for i, bg in enumerate(bgs):
        dest = out / f"{bg['id']}.png"
        if dest.exists() and not args.force:
            continue
        sc = C.reset_scene(args.engine, args.samples)
        sc.view_settings.view_transform = "Standard"
        sc.render.film_transparent = False
        sc.render.image_settings.color_depth = "8"
        sc.render.image_settings.color_mode = "RGB"
        sc.render.resolution_x, sc.render.resolution_y = W, H
        build_world(bg, seed=(i * 0.37) % 1.0)
        build_floor(bg["floor_tint"])
        C.add_area("sun", (-8, -6, 14), 1400, 16, target=(0, 4, 0))
        cam_d = bpy.data.cameras.new("cam")
        cam_d.lens, cam_d.sensor_width = 85, 36           # tele; horizon near mid-frame
        cam = bpy.data.objects.new("cam", cam_d)
        sc.collection.objects.link(cam)
        cam.location = (0, -16, 1.1)                       # Blender is Z-up: camera low over the floor
        cam.rotation_euler = (math.radians(90), 0, 0)      # looks along +Y, horizon at frame centre
        cam_d.shift_y = -0.01                              # horizon ≈ 0.51 H
        sc.camera = cam
        t = C.render_to(dest)
        C.log(f"plate {bg['id']}: {t:.1f}s")
        n += 1
    C.log(f"rendered {n} plates")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(C.script_args()))
