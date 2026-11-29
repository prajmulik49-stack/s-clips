"""instrument: guitar (spec v3 section 3).

Identity: a figure-eight body (smaller upper bout, larger lower bout, a waist), a dark sound hole (acoustic) or pickups and knobs
(electric), a long neck with a dark fretboard crossed by frets, a headstock with tuning pegs, a bridge and SIX strings running from
the bridge to the headstock. Proportions, body colour, body style, string and fret details are sampled.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import SEG_S
from engine.core.params import P
from engine.creative import kit, shapes
from engine.geom.grammar import Built, Grammar, Part, hsv, normalise, register, vcolor
from engine.geom.mesh import merge, transform
from engine.geom.xform import rot
from engine.unique.genome import Spec

KINDS = ["guitar"]
STYLES = ["acoustic", "electric"]


class Instrument(Grammar):
    name = "instrument"
    required_parts = ("body", "neck", "string")
    spec = Spec([
        P(KINDS, "kind", w=0.0001), P(STYLES, "style", w=1.0),
        P((0.3, 0.36), "upper_w"), P((0.4, 0.48), "lower_w"), P((0.28, 0.34), "upper_h"), P((0.38, 0.46), "lower_h"), P((0.8, 0.95), "waist", w=0.6), P((0.08, 0.14), "depth", w=0.5),
        P((0.8, 1.0), "neck_l"), P((0.09, 0.12), "neck_w", w=0.6), P((5, 9), "frets", integer=True, w=0.5), P((0.18, 0.24), "head_l", w=0.5), P((0.0, 1.0), "pickguard", w=0.4),
        P((0.0, 1.0), "tilt", w=0.4), P((0.0, 1.0), "burst", w=0.5),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P((0.5, 1.0), "sat1", w=0.5), P((0.5, 1.0), "val1", w=0.5), P((0.0, 1.0), "wood", w=0.8),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        return {"kind": ["guitar"], "hue1": P.hue([(0.06, 0.1, 3), (0.0, 1.0, 2)], "h")}

    def _build(self, g: dict, word: str) -> Built:
        wood = g["wood"] > P((0.4, 0.6), "wood.gate")
        c1 = kit.tint(hsv(P((0.06, 0.1), "w.h") if wood else g["hue1"], P((0.5, 0.8), "w.s") if wood else g["sat1"], P((0.5, 0.8), "w.v") if wood else g["val1"]), "body")
        c2 = kit.tint(hsv(g["hue2"], P((0.5, 1.0), "c2.s"), P((0.55, 1.0), "c2.v")), "c2")
        edge = tuple(P((0.3, 0.5), "edge.k") * x for x in c1)
        dark = (P((0.04, 0.1), "dk.r"), P((0.03, 0.08), "dk.g"), P((0.03, 0.08), "dk.b"))
        steel = (P((0.75, 0.88), "st.r"), P((0.76, 0.9), "st.g"), P((0.78, 0.92), "st.b"))
        elec = g["style"] == "electric"
        D = g["depth"] * (P((0.5, 0.7), "el.thin") if elec else 1.0)
        uw, lw, uh, lh = g["upper_w"], g["lower_w"], g["upper_h"], g["lower_h"]
        lower_c = np.array([0.0, lh, 0.0])
        upper_c = np.array([0.0, lh + uh - min(lh, uh) * P((0.3, 0.5), "waist.ov"), 0.0])       # the bouts overlap by a third: a clear waist
        out: list[Part] = []
        body_meshes = []
        for c, rx, ry in ((lower_c, lw, lh), (upper_c, uw, uh)):
            m = shapes.ell(c, (rx, ry, D), c1, "bout", e=(P((0.8, 1.0), "bout.e"), 1.0))
            vcolor(m, shapes.pattern("gradient", c1, edge if g["burst"] > P((0.4, 0.6), "burst.gate") else c1, 1.0, P((0.5, 0.9), "burst.k"), 2 * lh + 2 * uh, "burst"))
            body_meshes.append(m)
        out.append(Part(merge(body_meshes), kit.glossy("body.mat"), "body"))
        top_y = upper_c[1] + uh
        # soundhole / pickups
        if not elec:
            out.append(Part(shapes.ell(np.array([0.0, lh * P((1.35, 1.55), "hole.y"), D * P((0.8, 0.95), "hole.z")]), (lw * P((0.32, 0.42), "hole.r"), lw * P((0.32, 0.42), "hole.r2"), D * P((0.12, 0.2), "hole.d")), dark, "hole"), kit.matte("hole.mat"), "hole"))
            out.append(Part(shapes.ring((0.0, lh * P((1.35, 1.55), "ros.y"), D * P((0.95, 1.1), "ros.z")), lw * P((0.38, 0.48), "ros.r"), lw * P((0.025, 0.04), "ros.t"), c2, "rosette"), kit.glossy("ros.mat"), "rosette"))
        else:
            for k in range(P((2, 3), "pk.n", integer=True)):
                out.append(Part(shapes.box((0.0, lh * P((1.1, 1.25), "pk.y0") + k * lh * P((0.25, 0.35), "pk.dy"), D * P((0.9, 1.05), "pk.z")), (lw * P((0.7, 0.85), "pk.w"), lh * P((0.09, 0.13), "pk.h"), D * P((0.2, 0.3), "pk.d")), dark, "pickup", rnd=P((0.3, 0.5), "pk.r")),
                                kit.rubber("pk.mat"), "pickup"))
            for k in range(2):
                out.append(Part(shapes.blob((lw * P((0.5, 0.65), "kn.x") * (1 if k else -1), lh * P((0.55, 0.75), "kn.y"), D * P((0.9, 1.05), "kn.z")), lw * P((0.06, 0.09), "kn.r"), steel, "knob"), kit.metal("kn.mat"), "knob"))
        if g["pickguard"] > P((0.5, 0.7), "pg.gate"):
            out.append(Part(shapes.ell((lw * P((0.2, 0.3), "pg.x"), lh * P((1.0, 1.2), "pg.y"), D * P((0.85, 0.95), "pg.z")), (lw * P((0.3, 0.4), "pg.w"), lh * P((0.4, 0.55), "pg.h"), D * P((0.08, 0.14), "pg.d")), c2, "pickguard"), kit.glossy("pg.mat"), "pickguard"))
        out.append(Part(shapes.box((0.0, lh * P((0.4, 0.55), "br.y"), D * P((0.95, 1.1), "br.z")), (lw * P((0.5, 0.7), "br.w"), lh * P((0.05, 0.08), "br.h"), D * P((0.25, 0.4), "br.d")), dark, "bridge", rnd=P((0.3, 0.5), "br.r")), kit.matte("br.mat"), "bridge"))
        # neck, fretboard, frets, headstock, pegs, strings
        nl, nw = g["neck_l"], g["neck_w"]
        n0, n1 = top_y - uh * P((0.2, 0.35), "neck.in"), top_y + nl
        out.append(Part(shapes.box((0.0, (n0 + n1) / 2, 0.0), (nw, n1 - n0, D * P((0.55, 0.8), "neck.d")), c1, "neck", rnd=P((0.2, 0.4), "neck.r")), kit.matte("neck.mat"), "neck"))
        fb_z = D * P((0.35, 0.45), "fb.z")
        out.append(Part(shapes.box((0.0, (n0 + n1) / 2, fb_z), (nw * P((0.86, 0.95), "fb.w"), n1 - n0, D * P((0.1, 0.16), "fb.d")), dark, "fretboard", rnd=P((0.15, 0.3), "fb.r")), kit.matte("fb.mat"), "fretboard"))
        nf = int(g["frets"])
        fr = [shapes.box((0.0, top_y + nl * (i + 1) / (nf + 1), fb_z + D * P((0.08, 0.12), "fr.z")), (nw * P((0.9, 0.98), "fr.w"), nl * P((0.008, 0.014), "fr.h"), D * P((0.04, 0.07), "fr.d")), steel, "fret", rnd=P((0.3, 0.5), "fr.r")) for i in range(nf)]
        out.append(Part(merge(fr), kit.metal("fret.mat"), "fret"))
        hl = g["head_l"]
        hs = np.array([0.0, n1 + hl / 2, -D * P((0.0, 0.2), "hs.back")])
        out.append(Part(shapes.box(hs, (nw * P((1.3, 1.6), "hs.w"), hl, D * P((0.4, 0.6), "hs.d")), c1 if P.flag("hs.same") else dark, "headstock", rnd=P((0.3, 0.5), "hs.r"), rot=(P((-12.0, -4.0), "hs.tilt"), 0, 0)), kit.matte("hs.mat"), "headstock"))
        pegs = [shapes.blob((sgn * nw * P((0.95, 1.1), "pg.x2"), n1 + hl * (P((0.176, 0.224), "k83c76") + P((0.2464, 0.3136), "k83c82") * k), -D * P((0.05, 0.25), "pg.z2")), nw * P((0.14, 0.2), "pg.r"), steel, "peg") for sgn in (-1.0, 1.0) for k in range(3)]
        out.append(Part(merge(pegs), kit.metal("peg.mat"), "peg"))
        bridge_y, nut_y = lh * P((0.4, 0.55), "str.y0"), n1
        st = []
        n_str = P((6, 6), "str.n", integer=True)                     # six strings (identity)
        for k in range(n_str):
            x = (k - (n_str - 1) / 2) * nw * P((0.12, 0.14), "str.x")
            st.append(shapes.limb(np.array([x * P((1.0, 1.3), "str.wide"), bridge_y, D * P((1.05, 1.2), "str.z0")]), np.array([x, nut_y, fb_z + D * P((0.12, 0.18), "str.z1")]), P((0.004, 0.006), "str.r0"), P((0.004, 0.006), "str.r1"), steel, "string", seg=SEG_S, k=2))
        out.append(Part(merge(st), kit.metal("str.mat"), "string"))
        tilt = (g["tilt"] - 0.5) * P((10.0, 20.0), "tilt.deg")
        out = [Part(transform(p.mesh, rot("z", tilt)), p.material, p.name) for p in out]
        er = uw * P((0.17, 0.23), "eye.k") * g["eye_scale"]
        ep = np.array([0.0, upper_c[1] + uh * P((0.0, 0.2), "eye.y"), D * P((0.88, 0.96), "eye.z") + er * P((0.1, 0.4), "eye.out")])
        ep = (rot("z", tilt) @ np.append(ep, 1.0))[:3]
        out, ep2, er2, eg, s = normalise(out, ep, er, er * P((2.0, 2.4), "eye.gapk") * g["eye_gap"])
        return Built(out, ep2, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": "guitar"})


register(Instrument())
__all__ = ["Instrument", "KINDS"]
