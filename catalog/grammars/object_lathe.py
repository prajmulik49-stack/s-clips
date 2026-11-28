"""object_lathe: ball, balloon, cup, drum ... solids of revolution with patterns (spec v3 section 3, first four words).

Identity per kind: ball = sphere-like with panels/stripes; balloon = teardrop with a knot and a string; cup = tapered vessel with a
handle; drum = squat cylinder with rim bands and a skin. Every proportion, pattern and colour is a P parameter (meso genome or
micro draw); recipes reshape the body; colours get OKLCH micro-shifts.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, HALF_TURN, RING_L, RING_XS, SEG_L, SEG_M, SEG_S, TAU
from engine.core.params import P
from engine.creative import kit, parts
from engine.creative.recipe import shape_with_recipe
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, normalise, register, vcolor
from engine.unique.genome import Spec

KINDS = ["ball", "balloon", "cup", "drum"]
BALL_PATTERNS = ["solid", "stripes", "panels", "dots", "wedges", "swirl"]
ANY = P.hue([(0.0, 1.0)], "h")


class ObjectLathe(Grammar):
    name = "object_lathe"
    required_parts = ("body",)
    spec = Spec([
        P(KINDS, "kind", w=0.0001),
        P((0.8, 1.25), "h"), P((0.85, 1.15), "w", w=0.6), P((0.7, 1.4), "round"), P((-0.25, 0.3), "taper"), P((0.0, 1.0), "recipe_strength", w=0.6),
        P(BALL_PATTERNS, "pattern"), P((2.0, 8.0), "pat_scale", w=0.6), P((0.3, 0.9), "pat_amount", w=0.5),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P.hue([(0.0, 1.0)], "hue3"), P((0.55, 1.0), "sat", w=0.5), P((0.7, 1.0), "val", w=0.5),
        P((0.25, 1.0), "gloss", w=0.6), P((0.0, 1.0), "string", w=0.5), P((0.5, 1.0), "handle", w=0.5), P((2, 5), "bands", integer=True, w=0.5),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.4, 0.62), "eye_y", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        r: dict = {"kind": [word if word in KINDS else "ball"]}
        if word == "ball":
            r.update({"h": P((0.95, 1.05), "x"), "w": P((0.95, 1.05), "x"), "round": P((0.95, 1.05), "x"), "taper": P((0.0, 0.0), "x")})
        elif word == "balloon":
            r.update({"h": P((1.1, 1.3), "x"), "taper": P((0.12, 0.3), "x"), "pattern": ["solid", "stripes", "dots", "swirl"]})
        elif word == "cup":
            r.update({"h": P((0.85, 1.1), "x"), "taper": P((-0.25, -0.05), "x"), "pattern": ["solid", "stripes", "dots"]})
        else:
            r.update({"h": P((0.8, 0.95), "x"), "taper": P((-0.05, 0.05), "x"), "pattern": ["solid", "stripes", "wedges"]})
        return r

    def _build(self, g: dict, word: str) -> Built:
        kind = g["kind"]
        c1 = kit.tint(hsv(g["hue1"], g["sat"], g["val"]), "c1")
        c2 = kit.tint(hsv(g["hue2"], P((0.55, 0.95), "c2.s"), P((0.8, 1.0), "c2.v")), "c2")
        c3 = kit.tint(hsv(g["hue3"], P((0.4, 0.9), "c3.s"), P((0.85, 1.0), "c3.v")), "c3")
        a1, a2, a3 = np.array(c1), np.array(c2), np.array(c3)
        S = SEG_L
        H_, Wd = g["h"], g["w"]
        t = np.linspace(0, 1, RING_L + 2)[1:-1]
        if kind in ("ball", "balloon"):
            base = np.sin(np.pi * t) ** (1.0 / g["round"]) if kind == "ball" else np.sin(np.pi * t ** P((0.7, 0.85), "bal.gam")) ** (1.0 / g["round"])
            r0 = 0.5 * Wd * base * np.clip(1.0 - g["taper"] * (t - 0.5) * 2.0, P((0.3, 0.4), "wmin"), P((1.5, 1.8), "wmax"))
        elif kind == "cup":
            r0 = 0.5 * Wd * (P((0.78, 0.92), "cup.in") + (P((0.2, 0.32), "cup.out") - g["taper"] * P((0.3, 0.6), "cup.k")) * t) * np.clip(np.sin(np.pi * np.clip(t * P((1.0, 1.04), "cup.cap") + P((0.0, 0.02), "cup.off"), 0, 1)) ** P((0.15, 0.3), "cup.edge"), 0, 1)
        else:
            r0 = 0.5 * Wd * np.clip(np.sin(np.pi * t) ** P((0.12, 0.25), "drum.edge"), 0, 1) * (1.0 - g["taper"] * (t - 0.5))
        phi = np.linspace(0, TAU, S, endpoint=False)
        rings = [np.stack([r0[k] * np.cos(phi), np.full(S, H_ * tt), r0[k] * np.sin(phi)], 1) for k, tt in enumerate(t)]
        body = prim.rings_to_mesh([np.array([0.0, 0.0, 0.0]), *rings, np.array([0.0, H_, 0.0])])
        body, _rec = shape_with_recipe(body, ["bend", "taper", "inflate", "squash"], "body.recipe", g["recipe_strength"] * P((0.1, 0.35), "recipe.k"), [1])
        pat, ps, amt = g["pattern"], g["pat_scale"], g["pat_amount"]
        seed_a, band_w, dot_r, swirl_k = P((1, 9999), "seed", integer=True), P((0.35, 0.5), "band.w"), P((0.22, 0.34), "dot.r"), P((0.8, 1.6), "swirl.k")
        wedge_n = int(max(2, round(ps)))
        panel_s, panel_cut = P((1.4, 2.2), "panel.s"), P((0.15, 0.3), "panel.cut")
        top_of = max(H_, EPS)

        def colour(pos, nrm):
            ang = np.arctan2(pos[:, 2], pos[:, 0])
            u = np.clip(pos[:, 1] / top_of, 0, 1)
            rgb = np.tile(a1, (len(pos), 1))
            if pat == "stripes":
                m = (np.sin(u * ps * np.pi * 2) > 1.0 - band_w * 2 * amt)[:, None]
                rgb = np.where(m, a2, rgb)
            elif pat == "panels":
                q = np.floor(nrm * panel_s + 0.5)
                h = hash3(q, seed_a)
                rgb = np.where((h > 0.5)[:, None], a2, np.where((h > panel_cut)[:, None], a1, a3))
            elif pat == "dots":
                q = pos * ps
                cell = np.floor(q)
                loc = q - cell - 0.5
                m = ((hash3(cell, seed_a) > 1.0 - amt) & (np.linalg.norm(loc, axis=1) < dot_r))[:, None]
                rgb = np.where(m, a2, rgb)
            elif pat == "wedges":
                k = np.floor((ang / TAU + 0.5) * wedge_n).astype(int) % 3
                rgb = np.where((k == 0)[:, None], a1, np.where((k == 1)[:, None], a2, a3))
            elif pat == "swirl":
                m = (np.sin(ang * wedge_n + u * ps * swirl_k * np.pi) > 0)[:, None]
                rgb = np.where(m, a2, rgb)
            return rgb

        vcolor(body, colour)
        out = [Part(body, kit.glossy("body.mat") if g["gloss"] > 0.5 else kit.matte("body.mat"), "body")]
        top = np.array([0.0, H_, 0.0])
        if kind == "ball":
            ang = P((0.0, TAU), "valve.ang")
            at = np.array([np.cos(ang) * P((0.0, 0.2), "valve.off"), H_ * P((0.9, 1.0), "valve.y"), np.sin(ang) * P((0.0, 0.2), "valve.off2")])
            valve = kit.put(parts.sphere(), at, (0, 0, 0), (P((0.03, 0.06), "valve.w"), P((0.015, 0.03), "valve.h"), P((0.03, 0.06), "valve.d")), "valve", 0.0)
            out.append(Part(valve.colored(c3), kit.matte("valve.mat"), "valve"))
            seam = kit.put(prim.capsule(P((0.008, 0.016), "seam.r"), P((0.2, 0.5), "seam.l"), SEG_S, RING_XS), (0, H_ * 0.5, Wd * P((0.46, 0.5), "seam.z")), (0, 0, P((-30.0, 30.0), "seam.rot")), (1, 1, 1), "seam", 0.0)
            out.append(Part(seam.colored(kit.tint(tuple(P((0.28, 0.42), "seam.dark") * x for x in c1), "seam.c")), kit.matte("seam.mat"), "seam"))
        if kind == "balloon":
            knot = kit.put(parts.cone(P((0.05, 0.08), "knot.r"), P((0.08, 0.13), "knot.h"), "knot"), top * 0 + [0, -P((0.0, 0.03), "knot.sink"), 0], (HALF_TURN, 0, 0), (1, 1, 1), "knot")
            out.append(Part(knot.colored(c1), kit.glossy("knot.mat"), "knot"))
            if g["string"] > P((0.25, 0.4), "str.gate"):
                u = np.linspace(0, 1, SEG_M)
                path = np.stack([P((0.03, 0.09), "str.amp") * np.sin(u * P((3.0, 7.0), "str.turns")), -u * P((0.55, 0.9), "str.len"), 0 * u], 1)
                out.append(Part(kit.painted(prim.tube(path, P((0.006, 0.011), "str.r"), SEG_S), (P((0.85, 0.95), "str.c"),) * 3, "str.c"), kit.matte("str.mat"), "string"))
        elif kind == "cup":
            handle = np.array([[Wd * P((0.46, 0.52), "h.x0"), H_ * P((0.68, 0.78), "h.y0"), 0], [Wd * P((0.68, 0.84), "h.x1"), H_ * P((0.72, 0.82), "h.y1"), 0],
                               [Wd * P((0.7, 0.86), "h.x2"), H_ * P((0.36, 0.46), "h.y2"), 0], [Wd * P((0.44, 0.5), "h.x3"), H_ * P((0.28, 0.38), "h.y3"), 0]])
            out.append(Part(kit.painted(prim.tube(handle, P((0.035, 0.055), "h.r"), SEG_S), c2, "handle.c"), kit.glossy("handle.mat"), "handle"))
        elif kind == "drum":
            for k in range(int(g["bands"])):
                y = H_ * (k + 1) / (int(g["bands"]) + 1)
                band = kit.put(prim.torus(Wd * P((0.46, 0.5), "bd.r"), P((0.012, 0.022), "bd.t")) if hasattr(prim, "torus") else prim.capsule(P((0.01, 0.02), "bd.t"), P((0.0, 0.01), "bd.l"), SEG_S, 3),
                               (0, y, 0), (0, 0, 0), (1, 1, 1), "band", 0.0)
                out.append(Part(band.colored(c3), kit.metal("bd.mat"), "band"))
        ti = int(np.clip(g["eye_y"] * (RING_L - 1), 0, RING_L - 1))
        rr = float(r0[ti])
        eye_r = P((0.1, 0.14), "eye.base") * g["eye_scale"] * max(P((0.55, 0.65), "eye.lo"), min(P((1.2, 1.4), "eye.hi"), rr * 2.0))
        eye_pos = np.array([0.0, float(rings[ti][0, 1]), rr * P((0.9, 0.96), "eye.z") + eye_r * P((0.2, 0.3), "eye.out")])
        out, ep, er, eg, s = normalise(out, eye_pos, eye_r, eye_r * P((2.1, 2.45), "eye.gapk"))
        return Built(out, ep, er, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word})


register(ObjectLathe())
__all__ = ["ObjectLathe", "KINDS", "SEG_S"]
