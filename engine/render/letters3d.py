"""Scene composition primitives: ``Part`` / ``Placed`` items and ``stage_scene`` (sky -> mirrored items -> glossy floor with
contact shadows -> items). Letters and objects are built in engine/creative; this module only draws what it is given."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.geom.xform import compose, rot, scale, translate
from engine.render.gl import look_at, perspective
from engine.render.toy import GPUMesh, Lights, Material, ToyRenderer


@dataclass
class Part:
    gpu: GPUMesh
    material: Material
    local: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))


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
    roll: float = 0.0                                    # camera roll, degrees
    fog: float = 0.0                                     # 0..1 floor haze amount
    t: float = 0.0                                       # seconds, for drifting layers


def stage_scene(tr: ToyRenderer, stage: Stage, items: list[Placed]) -> None:
    """One frame: sky -> mirrored items -> glossy floor (+ shadows) -> items. Caller does gl.begin()/end()/read()."""
    gl = tr.gl
    r = np.radians(stage.roll)
    tr.set_camera(look_at(stage.eye, stage.target, (np.sin(r), np.cos(r), 0.0)), perspective(stage.fov, gl.W / gl.H, 0.05, 120.0), stage.eye)
    tr.set_lights(stage.lights)
    tr.floor_col = tuple(map(float, stage.floor))
    tr.draw_sky(stage.top, stage.mid, stage.bot, stage.horizon, stage.glow, stage.glow_col, stage.layers, stage.t)
    mirror = scale(1.0, -1.0, 1.0)
    for it in items:                                          # reflections first (they sit below the floor plane)
        base = it.model()
        for p in it.parts:
            tr.draw(p.gpu, mirror @ base @ p.local, p.material, reflect=True)
    shadows = [(it.pos[0], it.pos[2], 0.55 * it.scale_, it.shadow) for it in items]
    tr.draw_floor(stage.floor, stage.floor2, stage.floor_kind, stage.floor_scale, stage.reflectivity, stage.bot, shadows, stage.fog)
    for it in items:
        base = it.model()
        for p in it.parts:
            tr.draw(p.gpu, base @ p.local, p.material)


def release_parts(parts: list[Part]) -> None:
    for p in parts:
        p.gpu.release()


__all__ = ["Part", "Placed", "Stage", "release_parts", "stage_scene"]
