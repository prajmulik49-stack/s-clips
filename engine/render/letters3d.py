"""A 3D letter as the show uses it: extruded glyph + googly eyes, with a ``LetterLook`` (font, extrusion, bevel,
material, colours) that the uniqueness engine will sample from a genome (M2). ``stage_scene`` renders a list of
placed items over a sky, a mirror floor and contact shadows."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.geom import face
from engine.geom.mesh import Mesh, transform
from engine.geom.text import letter_mesh
from engine.geom.xform import compose, rot, scale, translate
from engine.render.gl import look_at, perspective
from engine.render.toy import GPUMesh, Lights, Material, ToyRenderer


@dataclass
class LetterLook:
    font: Path
    char: str
    depth: float = 0.30
    bevel: float = 0.05
    tint: tuple[float, float, float] = (0.9, 0.2, 0.2)
    col2: tuple[float, float, float] = (1.0, 0.8, 0.2)
    pattern: str = "solid"
    pscale: float = 3.0
    pphase: float = 0.0
    spec: float = 0.55
    shin: float = 48.0
    rim: float = 0.22
    pupil: tuple[float, float] = (0.2, -0.1)
    eye_scale: float = 1.0


@dataclass
class Part:
    gpu: GPUMesh
    material: Material
    local: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))


def build_letter_parts(tr: ToyRenderer, look: LetterLook) -> list[Part] | None:
    """Mesh + eyes -> GPU parts (body, eye whites, pupils, highlights), all in letter space (cap height 1, baseline y=0)."""
    m = letter_mesh(look.font, look.char, look.depth, look.bevel)
    if m is None:
        return None
    ex, ey, esize = (float(m.anchors["eye"][0]), float(m.anchors["eye"][1]), float(m.anchors["eye_size"][0]))
    r = float(np.clip(0.40 * esize * look.eye_scale, 0.05, 0.16))
    z = look.depth / 2 + r * 0.30
    parts = [Part(tr.upload(m.colored((1, 1, 1))),
                  Material(tint=look.tint, col2=look.col2, pattern=look.pattern, pscale=look.pscale,
                           pphase=look.pphase, spec=look.spec, shin=look.shin, rim=look.rim))]
    mats = {"white": Material(spec=0.9, shin=90, rim=0.0), "pupil": Material(spec=0.8, shin=120, rim=0.0),
            "highlight": Material(spec=0.0, rim=0.0, emit=0.9)}
    pl = (look.pupil[0], look.pupil[1])
    for kind, em in face.eye_pair(r, gap=r * 2.25, pupil_l=pl, pupil_r=pl):
        parts.append(Part(tr.upload(em), mats[kind], translate(ex, ey, z)))
    return parts


@dataclass
class LetterBody:
    """A letter without its eyes (the eyes are animated per frame by ``eyes3d``)."""
    part: Part
    eye_xy: tuple[float, float]
    eye_radius: float
    eye_z: float
    depth: float


def build_letter_body(tr: ToyRenderer, look: LetterLook) -> LetterBody | None:
    m = letter_mesh(look.font, look.char, look.depth, look.bevel)
    if m is None:
        return None
    ex, ey, esize = (float(m.anchors["eye"][0]), float(m.anchors["eye"][1]), float(m.anchors["eye_size"][0]))
    r = float(np.clip(0.40 * esize * look.eye_scale, 0.05, 0.16))
    part = Part(tr.upload(m.colored((1, 1, 1))),
                Material(tint=look.tint, col2=look.col2, pattern=look.pattern, pscale=look.pscale, pphase=look.pphase,
                         spec=look.spec, shin=look.shin, rim=look.rim))
    return LetterBody(part, (ex, ey), r, look.depth / 2 + r * 0.30, look.depth)


@dataclass
class Placed:
    parts: list[Part]
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    scale_: float = 1.0
    squash: float = 1.0
    shadow: float = 0.55
    roll: float = 0.0
    sx: float = 1.0

    def model(self) -> np.ndarray:
        return compose(translate(*self.pos), rot("y", self.yaw), rot("z", self.roll),
                       scale(self.scale_ * self.sx, self.scale_ * self.squash, self.scale_ * self.sx))


@dataclass
class Stage:
    top: tuple[float, float, float] = (0.50, 0.70, 0.95)
    mid: tuple[float, float, float] = (0.80, 0.88, 1.0)
    bot: tuple[float, float, float] = (0.96, 0.97, 1.0)
    horizon: float = 0.45
    glow: tuple[float, float] = (0.5, 0.78)
    glow_col: tuple[float, float, float] = (1.0, 0.95, 0.85)
    floor: tuple[float, float, float] = (0.86, 0.88, 0.96)
    floor2: tuple[float, float, float] = (0.78, 0.80, 0.92)
    floor_kind: str = "plain"
    floor_scale: float = 0.8
    reflectivity: float = 0.50
    lights: Lights = field(default_factory=Lights)
    eye: tuple[float, float, float] = (0.0, 0.8, 3.4)
    target: tuple[float, float, float] = (0.0, 0.5, 0.0)
    fov: float = 34.0
    layers: list = field(default_factory=list)          # [(type, rgb, (a, b, c, alpha))]; see SKY_FS
    t: float = 0.0                                       # seconds, for drifting layers


def stage_scene(tr: ToyRenderer, stage: Stage, items: list[Placed]) -> None:
    """One frame: sky -> mirrored items -> glossy floor (+ shadows) -> items. Caller does gl.begin()/end()/read()."""
    gl = tr.gl
    tr.set_camera(look_at(stage.eye, stage.target), perspective(stage.fov, gl.W / gl.H, 0.05, 120.0), stage.eye)
    tr.set_lights(stage.lights)
    tr.floor_col = tuple(map(float, stage.floor))
    tr.draw_sky(stage.top, stage.mid, stage.bot, stage.horizon, stage.glow, stage.glow_col, stage.layers, stage.t)
    mirror = scale(1.0, -1.0, 1.0)
    for it in items:                                          # reflections first (they sit below the floor plane)
        base = it.model()
        for p in it.parts:
            tr.draw(p.gpu, mirror @ base @ p.local, p.material, reflect=True)
    shadows = [(it.pos[0], it.pos[2], 0.55 * it.scale_, it.shadow) for it in items]
    tr.draw_floor(stage.floor, stage.floor2, stage.floor_kind, stage.floor_scale, stage.reflectivity, stage.bot, shadows)
    for it in items:
        base = it.model()
        for p in it.parts:
            tr.draw(p.gpu, base @ p.local, p.material)


def release_parts(parts: list[Part]) -> None:
    for p in parts:
        p.gpu.release()


__all__ = ["LetterLook", "Mesh", "Part", "Placed", "Stage", "build_letter_parts", "release_parts", "stage_scene",
           "transform"]
