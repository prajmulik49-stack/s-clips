"""Structural curve maths (numerical, not creative): cubic-bezier easing, damped-spring responses, pulses.
The *parameters* of every curve are sampled in engine/creative/motion.py; this module only evaluates them."""
from __future__ import annotations

import math

import numpy as np

NEWTON_ITERS = 8
BISECT_ITERS = 24
TOL = 1e-5


def bezier_ease(x1: float, y1: float, x2: float, y2: float, t: float) -> float:
    """CSS-style cubic-bezier easing: y as a function of x=t for control points (x1,y1) (x2,y2); (0,0) and (1,1) fixed."""
    t = min(max(t, 0.0), 1.0)

    def bx(s: float) -> float:
        return 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s * s * x2 + s ** 3

    def by(s: float) -> float:
        return 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s * s * y2 + s ** 3

    def dbx(s: float) -> float:
        return 3 * (1 - s) ** 2 * x1 + 6 * (1 - s) * s * (x2 - x1) + 3 * s * s * (1 - x2)

    s = t
    for _ in range(NEWTON_ITERS):
        e = bx(s) - t
        if abs(e) < TOL:
            return by(s)
        d = dbx(s)
        if abs(d) < TOL:
            break
        s -= e / d
    lo, hi = 0.0, 1.0
    for _ in range(BISECT_ITERS):
        s = (lo + hi) / 2
        if bx(s) < t:
            lo = s
        else:
            hi = s
    return by(s)


def spring_osc(t: float, stiffness: float, damping: float) -> float:
    """Free damped-spring oscillation starting at 1 with zero velocity: exp(-c t / 2) * cos(w_d t) (impact squash, settle)."""
    if t <= 0:
        return 1.0
    w2 = stiffness - (damping / 2) ** 2
    wd = math.sqrt(w2) if w2 > 0 else 0.0
    return math.exp(-damping * t / 2) * math.cos(wd * t)


def spring_ring(t: float, stiffness: float, damping: float) -> float:
    """Damped sine starting at 0: the overshoot-and-settle term added after a move lands."""
    if t <= 0:
        return 0.0
    w2 = stiffness - (damping / 2) ** 2
    wd = math.sqrt(w2) if w2 > 0 else 0.0
    return math.exp(-damping * t / 2) * math.sin(wd * t)


def pulse(frames_since_beat: float, decay_frames: float) -> float:
    return float(np.exp(-frames_since_beat / max(decay_frames, 1e-6)))
