"""Shared Blender helpers (run inside ``blender -b -P script.py -- args``).

Imports ``bpy`` so it is NOT importable from the normal Python env; pure-Python logic (anchors,
packing, geometry) lives in ``engine/`` and is passed in via JSON files.

Look-dev frozen here (spec §4.1): white-only lights, telephoto camera slightly below the glyph
looking up, neutral white plastic, linear 16-bit output ("Raw" view transform).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

CAP_PX = 640            # pixels per cap height at the glyph plane (1080p largest on-screen size)
CANVAS = 1024           # square render canvas for letters (cropped to alpha bbox afterwards)
FOCAL_EQUIV = 135.0     # mm, 35 mm equivalent → telephoto
CAM_DIST = 6.0          # cap units from camera to glyph plane
ALBEDO = 0.8
D_SCALE = 1.0           # diffuse-light scale stored in meta; calibrated in look-dev (see tools/)


def script_args() -> list[str]:
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--engine", default="eevee", choices=["eevee", "cycles"])
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--out", default="assets")
    p.add_argument("--force", action="store_true", help="re-render even if outputs exist")
    p.add_argument("--look", default="", help="look-dev overrides, e.g. light=0.8,coat=0.5")
    return p


def apply_look(spec: str) -> None:
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        LOOK[k] = float(v)


def log(*a) -> None:
    print("[abc]", *a, flush=True)


def reset_scene(engine: str = "eevee", samples: int = 48) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    if engine == "eevee":
        sc.render.engine = "BLENDER_EEVEE_NEXT"
        e = sc.eevee
        e.taa_render_samples = samples
        for attr, val in (("use_shadows", True), ("use_raytracing", False),
                          ("use_gtao", False), ("use_fast_gi", False)):
            if hasattr(e, attr):
                setattr(e, attr, val)
        if hasattr(e, "shadow_ray_count"):
            e.shadow_ray_count = 2
            e.shadow_step_count = 6
    else:
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.samples = max(samples, 32)
        sc.cycles.use_denoising = True
        if hasattr(sc.cycles, "denoiser"):
            sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "16"
    sc.render.image_settings.compression = 15
    sc.view_settings.view_transform = "Raw"   # linear light straight into the PNG
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.display_settings.display_device = "sRGB"
    sc.render.resolution_percentage = 100
    sc.render.use_persistent_data = True
    sc.render.threads_mode = "AUTO"
    return sc


def white_world(strength: float = 0.35) -> None:
    w = bpy.data.worlds.new("W")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = strength
    bpy.context.scene.world = w


def add_area(name: str, loc, energy: float, size: float, target=(0, 0.5, 0)) -> bpy.types.Object:
    d = bpy.data.lights.new(name, "AREA")
    d.energy, d.size, d.color = energy, size, (1, 1, 1)
    d.shape = "DISK"
    o = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    direction = Vector(target) - Vector(loc)
    o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return o


# Frozen from tools/lookdev_letters.py ("glossy2" variant, bevel bumped for the chamfered ref look)
LOOK = {"light": 0.75, "coat": 1.0, "rough": 0.18, "spec": 0.8, "key_size": 2.2, "world": 0.30}


def light_rig(scale: float | None = None) -> None:
    """White-only lights: key softbox top-left, fill front-right, rim back-right (spec §4.1)."""
    k = LOOK["light"] if scale is None else scale
    white_world(LOOK["world"])
    add_area("key", (-3.2, 4.2, 5.5), 520 * k, LOOK["key_size"])
    add_area("fill", (3.8, 0.6, 5.0), 140 * k, 4.0)
    add_area("rim", (3.0, 2.8, -3.2), 380 * k, 2.2)


def toy_material(name: str = "toy", spec: bool = True) -> bpy.types.Material:
    """Neutral white plastic: base 0.8, roughness 0.25, specular 0.5, clearcoat 0.3."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (ALBEDO, ALBEDO, ALBEDO, 1)
    p.inputs["Roughness"].default_value = LOOK["rough"]
    p.inputs["Metallic"].default_value = 0.0
    p.inputs["Specular IOR Level"].default_value = LOOK["spec"] if spec else 0.0
    p.inputs["Coat Weight"].default_value = LOOK["coat"] if spec else 0.0
    p.inputs["Coat Roughness"].default_value = 0.08
    return m


def set_spec(mat: bpy.types.Material, on: bool) -> None:
    p = mat.node_tree.nodes["Principled BSDF"]
    p.inputs["Specular IOR Level"].default_value = LOOK["spec"] if on else 0.0
    p.inputs["Coat Weight"].default_value = LOOK["coat"] if on else 0.0


def make_camera(target: Vector, canvas_w: int, canvas_h: int, cap_px: float = CAP_PX,
                dist: float = CAM_DIST, focal: float = 100.0, drop: float = 0.4
                ) -> bpy.types.Object:
    """Telephoto camera ``drop`` cap-units below the target, aimed up at it. The sensor width is
    solved so that exactly ``cap_px`` pixels equal one cap height at the target plane."""
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = focal
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start, cam_data.clip_end = 0.1, 100
    vis_w = canvas_w / cap_px                       # world width visible at the target plane
    cam_data.sensor_width = vis_w * focal / dist
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (target.x, target.y - drop, dist)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc = bpy.context.scene
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = canvas_w, canvas_h
    return cam


def project(cam: bpy.types.Object, p: Vector, w: int, h: int) -> tuple[float, float]:
    from bpy_extras.object_utils import world_to_camera_view

    c = world_to_camera_view(bpy.context.scene, cam, p)
    return c.x * w, (1.0 - c.y) * h


def render_to(path: Path) -> float:
    path = Path(path).resolve()        # Blender resolves relative paths against the drive root
    path.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return time.time() - t


def read_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def deg(x: float) -> float:
    return math.radians(x)
