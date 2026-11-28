"""Micro-variation kit (spec v3 section 0, "micro is always freshly random"): per-part jitter of size / angle / position,
OKLCH colour micro-shifts, and material generators. Every number is a ``P(...)`` draw from the active build context, so two
builds of the *same genome* with different micro seeds differ in every part and every colour, and the variation report logs it.
"""
from __future__ import annotations

import numpy as np

from engine.core.oklch import shift
from engine.core.params import P
from engine.geom.grammar import Part, place
from engine.geom.material import Material
from engine.geom.mesh import Mesh


def jitter_scale(key: str) -> tuple[float, float, float]:
    """A common +-few % size jitter plus a smaller per-axis one."""
    s = P((0.94, 1.07), f"{key}.js")
    return (s * P((0.97, 1.03), f"{key}.jx"), s * P((0.97, 1.03), f"{key}.jy"), s * P((0.97, 1.03), f"{key}.jz"))


def jitter_deg(key: str) -> tuple[float, float, float]:
    return (P((-3.5, 3.5), f"{key}.rx"), P((-3.5, 3.5), f"{key}.ry"), P((-3.5, 3.5), f"{key}.rz"))


def jitter_pos(key: str, size: float) -> tuple[float, float, float]:
    return tuple(size * P((-0.03, 0.03), f"{key}.p{a}") for a in "xyz")


def put(mesh: Mesh, pos, rot_deg=(0, 0, 0), scl=(1, 1, 1), key: str = "part", amount: float = 1.0) -> Mesh:
    """``place`` with micro jitter on position, rotation and scale (``amount`` scales the jitter, 0 = none)."""
    js, jr, jp = jitter_scale(key), jitter_deg(key), jitter_pos(key, float(np.mean(scl)) if np.ndim(scl) else float(scl))
    pos = tuple(float(p) + amount * j for p, j in zip(pos, jp, strict=True))
    rot_deg = tuple(float(r) + amount * j for r, j in zip(rot_deg, jr, strict=True))
    scl = tuple(float(s) * (1.0 + amount * (j - 1.0)) for s, j in zip(scl, js, strict=True))
    return place(mesh, pos, rot_deg, scl)


def tint(rgb, key: str) -> tuple[float, float, float]:
    """Per-instance colour micro-shift in OKLCH: hue +-, chroma +-, lightness +-."""
    return shift(rgb, P((-0.012, 0.012), f"{key}.dh"), P((-0.022, 0.022), f"{key}.dc"), P((-0.035, 0.035), f"{key}.dl"))


def painted(mesh: Mesh, rgb, key: str) -> Mesh:
    return mesh.colored(tint(rgb, key))


# ───────────────────────── materials (every number sampled) ─────────────────────────
def matte(key: str) -> Material:
    return Material(spec=P((0.08, 0.3), f"{key}.spec"), shin=P((10.0, 34.0), f"{key}.shin"), rim=P((0.12, 0.3), f"{key}.rim"))


def glossy(key: str) -> Material:
    return Material(spec=P((0.45, 1.0), f"{key}.spec"), shin=P((40.0, 120.0), f"{key}.shin"), rim=P((0.1, 0.32), f"{key}.rim"))


def rubber(key: str) -> Material:
    return Material(spec=P((0.1, 0.3), f"{key}.spec"), shin=P((12.0, 28.0), f"{key}.shin"), rim=P((0.04, 0.14), f"{key}.rim"))


def metal(key: str) -> Material:
    return Material(spec=P((0.7, 1.0), f"{key}.spec"), shin=P((60.0, 130.0), f"{key}.shin"), rim=P((0.1, 0.3), f"{key}.rim"))


def glass(key: str) -> Material:
    return Material(spec=P((0.85, 1.0), f"{key}.spec"), shin=P((70.0, 130.0), f"{key}.shin"), rim=P((0.25, 0.45), f"{key}.rim"))


def glow(key: str) -> Material:
    return Material(spec=P((0.5, 1.0), f"{key}.spec"), shin=P((40.0, 100.0), f"{key}.shin"), rim=P((0.0, 0.1), f"{key}.rim"),
                    emit=P((0.3, 0.7), f"{key}.emit"))


def part(mesh: Mesh, material: Material, name: str) -> Part:
    return Part(mesh, material, name)
