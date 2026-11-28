"""Googly-eye behaviour for the 3D rig: pupils are damped springs driven by the owner's acceleration (they lag, slosh and
settle), plus random blinks. The whole trajectory is simulated once from frame 0 so ``state(f)`` is a pure function of
the frame (determinism). Eye parts reuse one shared unit sphere with per-frame local transforms (no mesh rebuilds).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from engine.geom.material import Material
from engine.geom.xform import compose, scale, translate
from engine.render.letters3d import Part
from engine.render.toy import ToyRenderer

EYE_MATS = {"white": Material(spec=0.9, shin=90, rim=0.0), "pupil": Material(spec=0.8, shin=120, rim=0.0),
            "highlight": Material(spec=0.0, rim=0.0, emit=0.9)}
WHITE, BLACK = (0.99, 0.99, 1.0), (0.03, 0.03, 0.05)


class EyeRig:
    """Pupil spring + blink schedule for one pair of eyes."""

    def __init__(self, rng: np.random.Generator, n_frames: int, accel: Callable[[int], tuple[float, float]], fps: int = 30,
                 stiffness: float = 70.0, damping: float = 6.5, gain: float = 0.02, first_blink: float = 0.8):
        dt = 1.0 / fps
        pos = np.zeros(2)
        vel = np.zeros(2)
        self.pupil = np.zeros((n_frames + 1, 2))
        for f in range(n_frames + 1):
            ax, ay = accel(f)
            a_in = np.array([ax, ay]) * gain * fps * fps
            for _ in range(3):                                           # substeps for stability
                h = dt / 3
                vel += (-stiffness * pos - damping * vel - a_in) * h
                pos += vel * h
                n = np.linalg.norm(pos)
                if n > 1.0:                                              # the eyeball wall
                    pos *= 1.0 / n
                    vel *= 0.4
            self.pupil[f] = pos
        # idle look-around so pupils are alive even when the owner is still
        ph = rng.uniform(0, 2 * np.pi, 2)
        w = rng.uniform(0.6, 1.4, 2)
        self.idle = np.stack([0.18 * np.sin(np.arange(n_frames + 1) / fps * w[0] * 2 + ph[0]),
                              0.12 * np.sin(np.arange(n_frames + 1) / fps * w[1] * 2 + ph[1])], 1)
        self.lid = np.zeros(n_frames + 1)
        t = first_blink * fps + rng.uniform(0, 30)
        while t < n_frames:
            for k in range(6):                                           # 6-frame blink: close, hold, open
                i = int(t) + k
                if i <= n_frames:
                    self.lid[i] = max(self.lid[i], [0.5, 1.0, 1.0, 0.7, 0.3, 0.1][k])
            t += rng.uniform(2.0, 4.6) * fps

    def state(self, f: int) -> tuple[tuple[float, float], float]:
        f = int(np.clip(f, 0, len(self.lid) - 1))
        p = np.clip(self.pupil[f] + self.idle[f], -1.0, 1.0)
        return (float(p[0]), float(p[1])), float(self.lid[f])


def eye_parts(tr: ToyRenderer, centre, radius: float, gap: float, pupil=(0.0, 0.0), lid: float = 0.0,
              pupil_frac: float = 0.5) -> list[Part]:
    """Two googly eyes centred on ``centre`` (x, y, z), built from the shared unit sphere."""
    sph = tr.unit_sphere()
    sq = max(1.0 - 0.92 * lid, 0.08)
    pr = radius * pupil_frac
    room = radius - pr
    out: list[Part] = []
    cx, cy, cz = (float(c) for c in centre)
    for sgn in (-1.0, 1.0):
        ex = cx + sgn * gap / 2
        px, py = pupil[0] * room, pupil[1] * room * sq
        white = Material(tint=WHITE, spec=0.9, shin=90, rim=0.0)
        out.append(Part(sph, white, compose(translate(ex, cy, cz), scale(radius, radius * sq, radius * 0.55))))
        out.append(Part(sph, Material(tint=BLACK, spec=0.8, shin=120, rim=0.0),
                        compose(translate(ex + px, cy + py, cz + radius * 0.40), scale(pr, pr * sq, pr * 0.55))))
        out.append(Part(sph, Material(tint=(1, 1, 1), spec=0.0, rim=0.0, emit=0.9),
                        compose(translate(ex + px + pr * 0.32, cy + py + pr * 0.34 * sq, cz + radius * 0.40 + pr * 0.45),
                                scale(pr * 0.24, pr * 0.24 * sq, pr * 0.14))))
    return out
