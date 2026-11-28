"""Googly-eye behaviour for the 3D rig: pupils are damped springs driven by the owner's acceleration (they lag, slosh and
settle), plus random blinks and idle look-around. Stiffness, damping, blink timing and idle amplitude come from the object's
``EyeStyle``. The whole trajectory is simulated once from frame 0 so ``state(f)`` is a pure function of the frame. Eye parts
reuse one shared unit sphere with per-frame local transforms (no mesh rebuilds)."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from engine.geom.material import Material
from engine.geom.xform import compose, scale, translate
from engine.render.letters3d import Part
from engine.render.toy import ToyRenderer

HL_THICK = 0.6                                              # highlight thickness relative to its width (structural)
WALL_DAMP = 0.4                                             # velocity kept when the pupil hits the eyeball wall (structural)
SUBSTEPS = 3                                                # spring integration substeps per frame (numerical stability)


class EyeRig:
    """Pupil spring + blink schedule for one pair of eyes."""

    def __init__(self, rng: np.random.Generator, n_frames: int, accel: Callable[[int], tuple[float, float]], style, fps: int,
                 first_blink: float):
        dt = 1.0 / fps
        pos = np.zeros(2)
        vel = np.zeros(2)
        self.pupil = np.zeros((n_frames + 1, 2))
        for f in range(n_frames + 1):
            ax, ay = accel(f)
            a_in = np.array([ax, ay]) * style.gain * fps * fps
            for _ in range(SUBSTEPS):
                h = dt / SUBSTEPS
                vel += (-style.stiffness * pos - style.damping * vel - a_in) * h
                pos += vel * h
                n = np.linalg.norm(pos)
                if n > 1.0:                                              # the eyeball wall
                    pos *= 1.0 / n
                    vel *= WALL_DAMP
            self.pupil[f] = pos
        ph = rng.uniform(0, 2 * np.pi, 2)
        w = rng.uniform(0.6, 1.4, 2)
        tt = np.arange(n_frames + 1) / fps
        self.idle = np.stack([style.idle_amp_x * np.sin(tt * w[0] * 2 + ph[0]), style.idle_amp_y * np.sin(tt * w[1] * 2 + ph[1])], 1)
        self.lid = np.zeros(n_frames + 1)
        shape = np.sin(np.linspace(0, np.pi, style.blink_len + 2)[1:-1])      # smooth close-open
        t = first_blink * fps + rng.uniform(0, fps)
        while t < n_frames:
            for k in range(style.blink_len):
                i = int(t) + k
                if i <= n_frames:
                    self.lid[i] = max(self.lid[i], shape[k])
            t += rng.uniform(style.blink_min, style.blink_max) * fps

    def state(self, f: int) -> tuple[tuple[float, float], float]:
        f = int(np.clip(f, 0, len(self.lid) - 1))
        p = np.clip(self.pupil[f] + self.idle[f], -1.0, 1.0)
        return (float(p[0]), float(p[1])), float(self.lid[f])


def eye_parts(tr: ToyRenderer, centre, radius: float, gap: float, style, pupil=(0.0, 0.0), lid: float = 0.0) -> list[Part]:
    """Two googly eyes centred on ``centre`` (x, y, z), built from the shared unit sphere."""
    sph = tr.unit_sphere()
    sq = max(1.0 - 0.92 * lid, 0.08)
    pr = radius * style.pupil_frac
    room = radius - pr
    out: list[Part] = []
    cx, cy, cz = (float(c) for c in centre)
    pz = radius * style.pupil_push
    for sgn in (-1.0, 1.0):
        ex = cx + sgn * gap / 2
        px, py = pupil[0] * room, pupil[1] * room * sq
        out.append(Part(sph, Material(tint=style.white_tint, spec=0.9, shin=90, rim=0.0),
                        compose(translate(ex, cy, cz), scale(radius, radius * sq, radius * style.depth))))
        out.append(Part(sph, Material(tint=style.pupil_tint, spec=0.8, shin=120, rim=0.0),
                        compose(translate(ex + px, cy + py, cz + pz), scale(pr, pr * sq, pr * style.pupil_squash))))
        hs = pr * style.hl_size
        out.append(Part(sph, Material(tint=(1, 1, 1), spec=0.0, rim=0.0, emit=0.9),
                        compose(translate(ex + px + pr * style.hl_dx, cy + py + pr * style.hl_dy * sq, cz + pz + pr * style.hl_push),
                                scale(hs, hs * sq, hs * HL_THICK))))
    return out
