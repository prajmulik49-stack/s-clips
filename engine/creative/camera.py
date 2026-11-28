"""Camera genome (spec v3 section 4): per block, a sampled camera path - dolly, orbit arc, tilt, roll, FOV breathing - with
beat-synced accents (shake or FOV punch). ``cam_at`` is a pure function of (genome, frame)."""
from __future__ import annotations

import numpy as np

from engine.core.consts import TAU
from engine.core.params import P
from engine.unique.genome import Spec

CAMERA_SPEC = Spec([
    P((-0.2, 0.24), "dolly"), P((-16.0, 16.0), "orbit_deg"), P((0.0, 1.0), "orbit_phase", w=0.4), P((-4.0, 6.0), "tilt_deg", w=0.7),
    P((-3.0, 3.0), "roll_deg", w=0.8), P((0.0, 1.4), "roll_wobble", w=0.6), P((2, 8), "roll_beats", integer=True, w=0.4),
    P((28.0, 41.0), "fov"), P((0.0, 3.5), "fov_breathe", w=0.7), P((2, 8), "breathe_beats", integer=True, w=0.4),
    P((0.6, 1.25), "height"), P((4.7, 6.0), "dist"), P((0.65, 1.0), "look_y", w=0.6), P((0.0, 1.0), "shake", w=0.6),
    P((3.0, 8.0), "accent_decay", w=0.4), P(["shake", "punch", "none"], "accent"), P((0.0, 5.0), "punch_deg", w=0.5),
    P((0.008, 0.03), "shake_amp", w=0.5), P((1.6, 2.6), "shake_f1", w=0.3), P((1.3, 2.2), "shake_f2", w=0.3),
])


def cam_at(g: dict, f: int, n: int, beat_f: float, kick: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(eye, target, fov_deg, roll_deg) at frame ``f`` of ``n``; ``kick`` is the 0..1 on-beat pulse."""
    u = f / max(n - 1, 1)
    target = np.array([0.0, g["look_y"], 0.0])
    dist = g["dist"] * (1.0 + g["dolly"] * u)
    ang = np.radians(g["orbit_deg"] * (u - 0.5))
    eye = np.array([np.sin(ang) * dist, g["height"] + np.tan(np.radians(g["tilt_deg"])) * dist * (u - 0.5), np.cos(ang) * dist])
    bt = f / beat_f
    roll = g["roll_deg"] + g["roll_wobble"] * np.sin(TAU * bt / max(g["roll_beats"], 1) + g["orbit_phase"] * TAU)
    fov = g["fov"] + g["fov_breathe"] * np.sin(TAU * bt / max(g["breathe_beats"], 1) + g["orbit_phase"] * TAU)
    if g["accent"] == "shake":
        a = g["shake_amp"] * g["shake"] * kick
        eye = eye + np.array([a * np.sin(f * g["shake_f1"]), a * np.cos(f * g["shake_f2"]), 0.0])
    elif g["accent"] == "punch":
        fov = fov - g["punch_deg"] * kick
    return eye, target, float(fov), float(roll)
