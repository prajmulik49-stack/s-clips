"""Shape helpers shared by the grammars (spec v3 section 3): ellipsoids, limbs between two points, rings, boxes, cones and colour
patterns. Every helper takes a ``key`` and draws its jitter from the active build context (``P``), so two builds of the same genome
never produce the same vertex twice. All meshes are closed manifolds returned already coloured."""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, QUAD, RING_M, RING_S, RING_XS, SEG_M, SEG_S, TAU
from engine.core.params import P
from engine.creative import kit
from engine.geom import primitives as prim
from engine.geom.grammar import Part, hash3
from engine.geom.mesh import Mesh


def ell(c, r, rgb, key: str, e=(1.0, 1.0), rot=(0.0, 0.0, 0.0), amount: float = 1.0, lat: int = RING_M, lon: int = SEG_M) -> Mesh:
    """Superellipsoid with radii ``r`` (3) centred at ``c``; ``e`` are the squareness exponents (1 = ellipsoid)."""
    m = prim.superellipsoid(1, 1, 1, e[0], e[1], lat, lon)
    return kit.painted(kit.put(m, tuple(c), rot, tuple(r), key, amount), rgb, key)


def blob(c, r: float, rgb, key: str, amount: float = 1.0) -> Mesh:
    """Small sphere of radius ``r``."""
    return kit.painted(kit.put(prim.sphere(1.0, RING_S, SEG_M), tuple(c), (0, 0, 0), (r, r, r), key, amount), rgb, key)


def limb(a, b, r0: float, r1: float, rgb, key: str, bow: float = 0.0, seg: int = SEG_S, k: int = QUAD) -> Mesh:
    """Tapered tube from point ``a`` to ``b`` (radius r0 -> r1); ``bow`` pushes the middle sideways (a gentle curve)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = b - a
    side = np.cross(d, np.array([0.0, 0.0, 1.0]))
    side = side / max(float(np.linalg.norm(side)), EPS) if float(np.linalg.norm(side)) > EPS else np.array([1.0, 0.0, 0.0])
    u = np.linspace(0, 1, k)
    path = np.stack([a + d * t + side * bow * np.sin(np.pi * t) * float(np.linalg.norm(d)) for t in u])
    return kit.painted(prim.tube(path, lambda t: r0 * (1 - t) + r1 * t, seg), rgb, key)


def chain(points, r0: float, r1: float, rgb, key: str, seg: int = SEG_S) -> Mesh:
    """Tube through ``points`` with a linear radius taper."""
    return kit.painted(prim.tube(np.asarray(points, np.float64), lambda t: r0 * (1 - t) + r1 * t, seg), rgb, key)


def ring(c, radius: float, thick: float, rgb, key: str, plane: str = "xy", n: int = SEG_M) -> Mesh:
    """A torus-like loop (tube along a circle) in the xy, xz or yz plane."""
    a = np.linspace(0, TAU, n + 1)
    cs, sn = np.cos(a) * radius, np.sin(a) * radius
    z = np.zeros_like(a)
    pts = {"xy": (cs, sn, z), "xz": (cs, z, sn), "yz": (z, cs, sn)}[plane]
    path = np.stack(pts, 1) + np.asarray(c, np.float64)
    return kit.painted(prim.tube(path, thick, SEG_S), rgb, key)


def box(c, size, rgb, key: str, rnd: float | None = None, rot=(0.0, 0.0, 0.0), amount: float = 1.0) -> Mesh:
    """Rounded box of full ``size`` (x, y, z) centred at ``c``."""
    m = prim.rounded_box(1.0, 1.0, 1.0, rnd if rnd is not None else P((0.25, 0.4), f"{key}.rnd"), SEG_S)
    return kit.painted(kit.put(m, tuple(c), rot, tuple(size), key, amount), rgb, key)


def cone_at(c, radius: float, height: float, rgb, key: str, rot=(0.0, 0.0, 0.0)) -> Mesh:
    """Cone with its base centred at ``c`` pointing +y (rotated by ``rot`` degrees)."""
    from engine.creative.parts import cone
    return kit.painted(kit.put(cone(radius, height, key), tuple(c), rot, (1, 1, 1), f"{key}.p", 0.0), rgb, key)


def capsule_at(c, radius: float, length: float, rgb, key: str, rot=(0.0, 0.0, 0.0), amount: float = 1.0) -> Mesh:
    return kit.painted(kit.put(prim.capsule(radius, max(length, radius), SEG_M, RING_XS), tuple(c), rot, (1, 1, 1), key, amount), rgb, key)


def lathe_at(profile, rgb, key: str, c=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), scl=(1.0, 1.0, 1.0), seg: int = SEG_M, cap: bool = True) -> Mesh:
    return kit.painted(kit.put(prim.lathe(np.asarray(profile, np.float64), seg, cap_ends=cap), tuple(c), rot, scl, key, 0.0), rgb, key)


def part(mesh: Mesh, mat, name: str) -> Part:
    return Part(mesh, mat, name)


# ───────────────────────── colour patterns ─────────────────────────
def pattern(kind: str, c1, c2, scale: float, amount: float, height: float, key: str):
    """Per-vertex colour function ``fn(pos, nrm) -> rgb`` for solid / stripes / spots / gradient / patches; all thresholds sampled."""
    a1, a2 = np.array(c1, np.float64), np.array(c2, np.float64)
    seed = P((1, 9999), f"{key}.seed", integer=True)
    stripe_w, spot_cut, spot_r, patch_cut = P((0.35, 0.55), f"{key}.sw"), P((0.5, 0.62), f"{key}.sc"), P((0.28, 0.36), f"{key}.sr"), P((0.45, 0.65), f"{key}.pc")
    freq = P((1.8, 2.6), f"{key}.sf")
    top = max(height, EPS)

    def fn(pos, nrm):
        rgb = np.tile(a1, (len(pos), 1))
        if kind == "stripes":
            sv = 0.5 + 0.5 * np.sin(pos[:, 1] * scale * freq + seed)
            rgb = np.where((sv > 1.0 - stripe_w * amount)[:, None], a2, rgb)
        elif kind == "spots":
            q = pos * scale
            loc = q - np.floor(q) - 0.5
            rgb = np.where(((hash3(np.floor(q), seed) > 1 - spot_cut * amount) & (np.linalg.norm(loc, axis=1) < spot_r))[:, None], a2, rgb)
        elif kind == "gradient":
            u = np.clip(pos[:, 1] / top, 0, 1)[:, None]
            rgb = rgb * (1 - u * amount) + a2 * (u * amount)
        elif kind == "patches":
            rgb = np.where((prim.value_noise3(pos * scale * 0.5, seed) > patch_cut - amount * stripe_w)[:, None], a2, rgb)
        return rgb
    return fn


PATTERN_KINDS = ["solid", "stripes", "spots", "gradient", "patches"]
