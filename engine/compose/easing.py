"""Easing functions and the damped-spring solver (spec §5.1). Pure Python, no Blender/OpenCV.

All easings map t∈[0,1] → progress with f(0)=0, f(1)=1 (clamped outside).
"""
from __future__ import annotations

import math
from collections.abc import Callable

Ease = Callable[[float], float]


def clamp01(t: float) -> float:
    return 0.0 if t < 0.0 else 1.0 if t > 1.0 else t


def linear(t: float) -> float:
    return clamp01(t)


def ease_in_quad(t: float) -> float:
    t = clamp01(t)
    return t * t


def ease_out_quad(t: float) -> float:
    t = clamp01(t)
    return 1 - (1 - t) * (1 - t)


def ease_in_out_quad(t: float) -> float:
    t = clamp01(t)
    return 2 * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2


def ease_in_cubic(t: float) -> float:
    t = clamp01(t)
    return t**3


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1 - (1 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4 * t**3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp01(t)
    c3 = s + 1
    return 1 + c3 * (t - 1) ** 3 + s * (t - 1) ** 2


def ease_out_elastic(t: float) -> float:
    t = clamp01(t)
    if t in (0.0, 1.0):
        return t
    c4 = (2 * math.pi) / 3
    return 2 ** (-10 * t) * math.sin((t * 10 - 0.75) * c4) + 1


def smoothstep(t: float) -> float:
    t = clamp01(t)
    return t * t * (3 - 2 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def remap(frame: float, start: float, dur: float, ease: Ease = linear) -> float:
    """Progress of ``frame`` through the window [start, start+dur) after easing."""
    if dur <= 0:
        return 1.0 if frame >= start else 0.0
    return ease((frame - start) / dur)


def spring_response(t: float, zeta: float, freq_hz: float) -> float:
    """Unit step response of an under-damped spring (spec §5.1):

    x(t) = 1 − e^{−ζωt} (cos ω_d t + (ζω/ω_d) sin ω_d t),   ω = 2π f,  ω_d = ω√(1−ζ²).

    Starts at 0 with zero velocity, overshoots, settles at 1. (The spec's shorthand omits the
    sine term, which leaves x'(0) ≠ 0; the full form is the physically correct step response.)
    """
    if t <= 0:
        return 0.0
    w = 2 * math.pi * freq_hz
    if zeta >= 1.0:  # critically/over-damped: no oscillation
        return 1 - (1 + w * t) * math.exp(-w * t)
    wd = w * math.sqrt(1 - zeta * zeta)
    return 1 - math.exp(-zeta * w * t) * (
        math.cos(wd * t) + (zeta * w / wd) * math.sin(wd * t))


class Spring:
    """Stateful 1-D damped spring integrated at a fixed timestep (semi-implicit Euler, substepped).

    Used for googly-eye pupils (spec §13.2): ``target`` is the rest/LookAt position and the
    driving *acceleration* of the host sprite is injected via :meth:`step`'s ``accel`` argument.
    Fully deterministic: no randomness, fixed ``dt``.
    """

    def __init__(self, x: float = 0.0, v: float = 0.0, freq_hz: float = 5.0, zeta: float = 0.35):
        self.x, self.v = x, v
        self.k = (2 * math.pi * freq_hz) ** 2
        self.c = 2 * zeta * 2 * math.pi * freq_hz

    def step(self, target: float, dt: float, accel: float = 0.0, substeps: int = 4) -> float:
        h = dt / substeps
        for _ in range(substeps):
            a = -self.k * (self.x - target) - self.c * self.v - accel
            self.v += a * h
            self.x += self.v * h
        return self.x
