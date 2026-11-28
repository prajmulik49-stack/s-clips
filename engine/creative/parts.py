"""Part library (spec v3 section 2): every part is a generator with sampled proportions, not a fixed mesh.

Parts return lists of ``Part`` (mesh + material + name) in object space and call ``P(...)`` for every proportion, so the
same ear/tail/wheel kind looks different each time it is built (micro) while the grammar's genome picks the kind (macro)
and the main proportions (meso).
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import (
    EPS,
    FULL_TURN,
    QUARTER_TURN,
    RING_L,
    RING_M,
    RING_S,
    RING_XS,
    SEG_L,
    SEG_M,
    SEG_S,
    SEG_XS,
    TAU,
)
from engine.core.params import P
from engine.creative import kit
from engine.geom import primitives as prim
from engine.geom.grammar import Part
from engine.geom.mesh import Mesh


def cone(radius: float, height: float, key: str, seg: int = SEG_M) -> Mesh:
    waist = P((0.5, 0.74), f"{key}.waist")
    return prim.lathe(np.array([[0.0, 0.0], [radius, EPS], [radius * waist, height * P((0.4, 0.6), f"{key}.waisty")], [0.0, height]]),
                      seg, cap_ends=False)


def sphere(lat: int = RING_S, lon: int = SEG_M) -> Mesh:
    return prim.sphere(1.0, lat, lon)


# ───────────────────────── fruit parts ─────────────────────────
def stem(kind: str, top: np.ndarray, length: float, thick: float, rgb, key: str) -> list[Part]:
    mat = kit.matte(f"{key}.mat")
    if kind == "stick":
        path = np.array([top + [0, -P((0.03, 0.07), f"{key}.sink"), 0], top + [P((-0.02, 0.02), f"{key}.bx"), length * 0.5, 0],
                         top + [P((-0.04, 0.04), f"{key}.tx"), length, P((-0.02, 0.02), f"{key}.tz")]])
        return [Part(kit.painted(prim.tube(path, lambda u: thick * (1.0 - P((0.15, 0.35), f"{key}.taper") * u), SEG_S), rgb, key), mat, "stem")]
    if kind == "curved":
        hook = P((0.3, 0.55), f"{key}.hook")
        path = np.array([top + [0, -P((0.03, 0.07), f"{key}.sink"), 0], top + [0, length * P((0.5, 0.6), f"{key}.mid"), 0], top + [length * hook, length * P((0.9, 1.0), f"{key}.sh"), 0],
                         top + [length * hook * 2, length * P((0.9, 1.1), f"{key}.endy"), 0]])
        return [Part(kit.painted(prim.tube(path, lambda u: thick * (1.0 - P((0.2, 0.4), f"{key}.taper") * u), SEG_S), rgb, key), mat, "stem")]
    if kind == "twig":
        path = np.array([top + [0, -P((0.03, 0.07), f"{key}.sink"), 0], top + [P((0.0, 0.03), f"{key}.bx"), length * P((0.55, 0.65), f"{key}.mid"), 0],
                         top + [P((0.02, 0.07), f"{key}.tx"), length * P((1.0, 1.2), f"{key}.len"), 0]])
        return [Part(kit.painted(prim.tube(path, lambda u: thick * (1.0 - P((0.45, 0.65), f"{key}.taper") * u), SEG_S), rgb, key), mat, "stem")]
    if kind == "knob":
        m = kit.put(sphere(), top + [0, length * P((0.25, 0.45), f"{key}.rise"), 0], (0, 0, 0),
                    (thick * P((1.8, 2.4), f"{key}.w"), thick * P((1.2, 1.7), f"{key}.h"), thick * P((1.8, 2.4), f"{key}.d")), f"{key}.knob")
        return [Part(kit.painted(m, rgb, key), mat, "stem")]
    return []


def leaf(count: int, top: np.ndarray, size: float, tilt: float, rgb, key: str) -> list[Part]:
    out = []
    for i in range(count):
        ls = size * P((0.85, 1.15), f"{key}.size")
        m = prim.superellipsoid(ls / 2, ls * P((0.02, 0.06), f"{key}.thick"), ls * P((0.22, 0.33), f"{key}.wide"), P((0.7, 1.2), f"{key}.e1"),
                                P((0.7, 1.2), f"{key}.e2"), RING_XS, SEG_M)
        ang = (i / max(count, 1)) * FULL_TURN + P((10.0, 35.0), f"{key}.phase")
        m = kit.put(m, top + [0, P((0.02, 0.1), f"{key}.rise"), 0], (0, ang, tilt + P((-8.0, 8.0), f"{key}.tilt")), (1, 1, 1), f"{key}.put", P((0.0, 1.0), f"{key}.jam"))
        out.append(Part(kit.painted(m, rgb, f"{key}.c"), kit.matte(f"{key}.mat"), "leaf"))
    return out


# ───────────────────────── animal parts ─────────────────────────
def ear(kind: str, size: float, key: str) -> Mesh:
    """Ear with its base at the origin pointing +y, thin in z."""
    thin = P((0.32, 0.5), f"{key}.thin")
    if kind == "pointy":
        return kit.put(cone(size * P((0.42, 0.58), f"{key}.w"), size * P((0.9, 1.15), f"{key}.h"), key), (0, 0, 0), (0, 0, 0), (1.0, 1.0, thin), f"{key}.e", 0.0)
    if kind == "tall_pointy":
        return kit.put(cone(size * P((0.34, 0.48), f"{key}.w"), size * P((1.35, 1.7), f"{key}.h"), key), (0, 0, 0), (0, 0, 0), (1.0, 1.0, thin), f"{key}.e", 0.0)
    if kind in ("round", "small_round", "big_round"):
        k = {"round": P((0.42, 0.58), f"{key}.k"), "small_round": P((0.3, 0.42), f"{key}.k"), "big_round": P((0.66, 0.9), f"{key}.k")}[kind]
        return kit.put(sphere(RING_S, SEG_M), (0, size * k * P((0.7, 0.9), f"{key}.rise"), 0), (0, 0, 0), (size * k, size * k * P((0.9, 1.1), f"{key}.ar"), size * P((0.14, 0.22), f"{key}.d")), f"{key}.e", 0.0)
    if kind == "long":
        r = size * P((0.14, 0.2), f"{key}.r")
        return kit.put(prim.capsule(r, size * P((1.1, 1.5), f"{key}.len"), SEG_S, RING_XS), (0, size * P((0.75, 0.95), f"{key}.rise"), 0),
                       (0, 0, 0), (1.0, 1.0, P((0.45, 0.65), f"{key}.thin")), f"{key}.e", 0.0)
    return kit.put(sphere(RING_S, SEG_M), (0, size * P((0.25, 0.35), f"{key}.rise"), 0), (0, 0, 0),
                   (size * P((0.3, 0.4), f"{key}.w"), size * P((0.55, 0.7), f"{key}.h"), size * P((0.1, 0.16), f"{key}.d")), f"{key}.e", 0.0)


def tail(kind: str, root: np.ndarray, length: float, up: float, rgb, rgb2, key: str) -> list[Part]:
    mat = kit.matte(f"{key}.mat")
    rad = P((0.045, 0.065), f"{key}.r")
    if kind == "long":
        path = np.array([root, root + [0, up * length * P((0.25, 0.35), f"{key}.a"), -length * P((0.3, 0.4), f"{key}.b")], root + [0, up * length * P((0.65, 0.85), f"{key}.c"), -length * P((0.55, 0.65), f"{key}.d")],
                         root + [0, up * length * P((0.9, 1.3), f"{key}.rise") + P((0.06, 0.14), f"{key}.lift"), -length * P((0.6, 0.8), f"{key}.back")]])
        return [Part(kit.painted(prim.tube(path, lambda u: rad * (1 - P((0.2, 0.4), f"{key}.taper") * u), SEG_S), rgb, key), mat, "tail")]
    if kind == "thin_tuft":
        path = np.array([root, root + [0, -P((0.03, 0.08), f"{key}.sag"), -length * P((0.35, 0.45), f"{key}.a")], root + [0, -length * P((0.14, 0.22), f"{key}.drop"), -length * P((0.55, 0.65), f"{key}.b")]])
        tuft = kit.put(sphere(RING_XS, SEG_S), path[-1] + [0, -P((0.02, 0.04), f"{key}.ty"), -P((0.02, 0.04), f"{key}.tz")], (0, 0, 0),
                       (P((0.05, 0.09), f"{key}.tw"), P((0.08, 0.13), f"{key}.th"), P((0.05, 0.09), f"{key}.td")), f"{key}.tuft", 0.0)
        return [Part(kit.painted(prim.tube(path, rad * P((0.55, 0.8), f"{key}.thin"), SEG_XS), rgb, key), mat, "tail"), Part(kit.painted(tuft, rgb2, f"{key}.tc"), mat, "tuft")]
    if kind == "curly":
        u = np.linspace(0, 1, SEG_L)
        turns = P((7.0, 11.0), f"{key}.turns")
        amp = P((0.05, 0.09), f"{key}.amp")
        path = np.stack([amp * np.sin(u * turns) * u, amp * P((0.75, 0.95), f"{key}.sq") * (1 - np.cos(u * turns)) * u + u * up * length * P((0.25, 0.35), f"{key}.lift"), -u * length * P((0.45, 0.65), f"{key}.reach")], 1) + root
        return [Part(kit.painted(prim.tube(path, rad * P((0.7, 0.95), f"{key}.thin"), SEG_XS), rgb, key), mat, "tail")]
    if kind == "bushy":
        m = kit.put(sphere(RING_M, SEG_M), root + [0, up * P((0.2, 0.3), f"{key}.lift") * length, -length * P((0.3, 0.38), f"{key}.back")], (-P((8.0, 16.0), f"{key}.pitch") * up, 0, 0),
                    (P((0.11, 0.18), f"{key}.w") + P((0.05, 0.07), f"{key}.ws") * length, P((0.13, 0.21), f"{key}.h") + P((0.06, 0.08), f"{key}.hs") * length, P((0.25, 0.35), f"{key}.ds") * length + P((0.08, 0.13), f"{key}.d")), f"{key}.b", 0.0)
        return [Part(kit.painted(m, rgb, key), mat, "tail")]
    if kind == "pom":
        m = kit.put(sphere(RING_S, SEG_S), root + [0, P((0.0, 0.04), f"{key}.rise"), -P((0.03, 0.07), f"{key}.back")], (0, 0, 0), tuple(P((0.08, 0.12), f"{key}.r{a}") for a in "xyz"), f"{key}.p", 0.0)
        return [Part(kit.painted(m, rgb2, key), mat, "tail")]
    m = kit.put(sphere(RING_S, SEG_S), root + [0, 0, -P((0.02, 0.05), f"{key}.back")], (0, 0, 0), (P((0.05, 0.075), f"{key}.w"), P((0.05, 0.075), f"{key}.h"), P((0.065, 0.095), f"{key}.d")), f"{key}.s", 0.0)
    return [Part(kit.painted(m, rgb, key), mat, "tail")]


def horn(kind: str, base: np.ndarray, sign: float, size: float, key: str) -> Part:
    ivory = (P((0.92, 0.98), f"{key}.r"), P((0.88, 0.95), f"{key}.g"), P((0.76, 0.86), f"{key}.b"))
    if kind == "curved":
        u = np.linspace(0, 1, RING_M + 2)
        reach = P((0.09, 0.15), f"{key}.reach")
        path = np.stack([sign * reach * size * np.sin(u * P((2.0, 2.8), f"{key}.sweep")), size * u * P((0.8, 1.0), f"{key}.rise"), 0 * u], 1) + base
        m = prim.tube(path, lambda uu: P((0.035, 0.055), f"{key}.r0") * (1 - P((0.85, 0.95), f"{key}.tip") * uu) + P((0.002, 0.006), f"{key}.min"), SEG_XS)
    else:
        m = kit.put(cone(P((0.05, 0.075), f"{key}.r") + size * P((0.1, 0.14), f"{key}.rw"), size * (P((1.3, 1.7), f"{key}.long") if kind == "long" else P((0.7, 0.9), f"{key}.short")), key),
                    base, (0, 0, -sign * P((10.0, 18.0), f"{key}.lean")), (1, 1, 1), f"{key}.h", 0.0)
    return Part(kit.painted(m, ivory, key), kit.glossy(f"{key}.mat"), "horn")


def mane(kind: str, head_c: np.ndarray, ha: float, hb: float, hc: float, size: float, rgb, key: str) -> list[Part]:
    mat = kit.matte(f"{key}.mat")
    if kind == "ring":
        m = kit.put(sphere(RING_M, SEG_M), head_c + [0, hb * P((0.05, 0.16), f"{key}.up"), -hc * P((0.5, 0.6), f"{key}.back")], (0, 0, 0),
                    (ha * P((1.0, 1.1), f"{key}.w") + size * P((0.3, 0.5), f"{key}.ws"), hb + size * P((0.35, 0.55), f"{key}.hs"), hc * P((0.5, 0.62), f"{key}.d")), f"{key}.r", 0.0)
        return [Part(kit.painted(m, rgb, key), mat, "mane")]
    n = P((8, 13), f"{key}.n", integer=True)
    out = []
    for i in range(n):
        a = TAU * i / n + P((-0.1, 0.1), f"{key}.ja")
        m = kit.put(sphere(RING_XS, SEG_S), head_c + [np.cos(a) * (ha + size * P((0.15, 0.25), f"{key}.rx")), np.sin(a) * (hb + size * P((0.15, 0.25), f"{key}.ry")), -hc * P((0.4, 0.5), f"{key}.back")],
                    (0, 0, 0), (size * P((0.42, 0.58), f"{key}.sx"), size * P((0.42, 0.58), f"{key}.sy"), size * P((0.34, 0.46), f"{key}.sz")), f"{key}.p", 0.0)
        out.append(Part(kit.painted(m, rgb, key), mat, "mane"))
    return out


def trunk(kind: str, head_c: np.ndarray, hb: float, hc: float, hs: float, rgb, key: str) -> Part:
    length = (P((0.5, 0.7), f"{key}.long") if kind == "long" else P((0.28, 0.42), f"{key}.short"))
    u = np.linspace(0, 1, RING_L)
    curl = P((0.18, 0.32), f"{key}.curl")
    path = np.stack([0 * u, head_c[1] - hb * P((0.1, 0.2), f"{key}.top") - u * length * P((0.85, 0.95), f"{key}.drop"),
                     head_c[2] + hc * P((0.75, 0.85), f"{key}.out") + curl * np.sin(u * P((2.3, 2.9), f"{key}.sweep")) * length], 1)
    m = prim.tube(path, lambda uu: hs * P((0.14, 0.19), f"{key}.r0") * (1 - P((0.5, 0.6), f"{key}.taper") * uu) + P((0.008, 0.014), f"{key}.tip"), SEG_S)
    return Part(kit.painted(m, rgb, key), kit.matte(f"{key}.mat"), "trunk")


# ───────────────────────── vehicle parts ─────────────────────────
def wheel(style: str, r: float, w: float, rim_rgb, key: str) -> list[Part]:
    tyre = prim.lathe(np.array([[0.0, -w / 2], [r * P((0.78, 0.86), f"{key}.in"), -w / 2], [r, -w * P((0.28, 0.36), f"{key}.sh")], [r, w * P((0.28, 0.36), f"{key}.sh2")],
                                [r * P((0.78, 0.86), f"{key}.in2"), w / 2], [0.0, w / 2]]), SEG_L, cap_ends=False)
    tyre = kit.put(tyre, (0, 0, 0), (0, 0, QUARTER_TURN), (1, 1, 1), f"{key}.t", 0.0)
    parts = [Part(kit.painted(tyre, (P((0.08, 0.16), f"{key}.tr"), P((0.08, 0.16), f"{key}.tg"), P((0.09, 0.18), f"{key}.tb")), f"{key}.tc"), kit.rubber(f"{key}.tm"), "tyre")]
    if style != "plain":
        rr = r * P((0.52, 0.64), f"{key}.rimr")
        rim = prim.lathe(np.array([[0.0, -w * P((0.5, 0.56), f"{key}.rimw")], [rr, -w * P((0.5, 0.56), f"{key}.rw1")], [rr, w * P((0.5, 0.56), f"{key}.rw2")], [0.0, w * P((0.5, 0.56), f"{key}.rw3")]]), SEG_M, cap_ends=False)
        rim = kit.put(rim, (0, 0, 0), (0, 0, QUARTER_TURN), (1, 1, 1), f"{key}.r", 0.0)
        parts.append(Part(kit.painted(rim, rim_rgb, f"{key}.rc"), kit.metal(f"{key}.rm"), "rim"))
    if style in ("hub", "star"):
        hub = kit.put(sphere(RING_XS, SEG_S), (0, 0, 0), (0, 0, 0), (w * P((0.55, 0.7), f"{key}.hw"), r * P((0.18, 0.26), f"{key}.hr"), r * P((0.18, 0.26), f"{key}.hr2")), f"{key}.h", 0.0)
        parts.append(Part(hub.colored((P((0.85, 0.95), f"{key}.hc"), P((0.85, 0.95), f"{key}.hc2"), P((0.86, 0.96), f"{key}.hc3"))), kit.metal(f"{key}.hm"), "hub"))
    if style == "star":
        n = P((4, 8), f"{key}.spokes", integer=True)
        for i in range(n):
            sp = prim.rounded_box(w * P((1.0, 1.12), f"{key}.sw"), r * P((0.1, 0.16), f"{key}.sh"), r * P((0.44, 0.58), f"{key}.sl"), P((0.4, 0.7), f"{key}.sr"), SEG_S)
            sp = kit.put(sp, (0, 0, 0), (i * FULL_TURN / n, 0, 0), (1, 1, 1), f"{key}.s", 0.0)
            parts.append(Part(sp.colored((P((0.8, 0.9), f"{key}.sc"), P((0.82, 0.92), f"{key}.sc2"), P((0.86, 0.95), f"{key}.sc3"))), kit.metal(f"{key}.sm"), "spoke"))
    return parts


def window(style: str, centre, wh: float, wl: float, depth: float, key: str) -> Mesh:
    x, y, z = centre
    if style == "round":
        return kit.put(sphere(RING_XS, SEG_M), (x, y, z), (0, 0, 0), (depth, min(wh, wl) * P((0.45, 0.55), f"{key}.r"), min(wh, wl) * P((0.45, 0.55), f"{key}.r2")), f"{key}.w", 0.0)
    rnd = P((0.85, 0.98), f"{key}.arch") if style == "arch" else P((0.25, 0.45), f"{key}.corner")
    return kit.put(prim.rounded_box(depth * 2, wh, wl, rnd, SEG_S), (x, y, z), (0, 0, 0), (1, 1, 1), f"{key}.w", 0.0)


def light(style: str, pos, size: float, key: str, emit_rgb) -> Part:
    if style == "round":
        m = sphere(RING_XS, SEG_S)
    else:
        m = prim.rounded_box(1.0, P((0.6, 0.8), f"{key}.ar"), P((0.4, 0.6), f"{key}.d"), P((0.3, 0.5), f"{key}.r"), SEG_S)
    m = kit.put(m, pos, (0, 0, 0), (size, size * P((0.9, 1.1), f"{key}.hv"), size * P((0.6, 0.8), f"{key}.dz")), f"{key}.l", 0.0)
    return Part(kit.painted(m, emit_rgb, key), kit.glow(f"{key}.m"), "light")


def mat_of(rgb) -> tuple[float, float, float]:
    return tuple(float(c) for c in rgb)


__all__ = ["cone", "ear", "horn", "leaf", "light", "mane", "mat_of", "stem", "tail", "trunk", "wheel", "window"]
