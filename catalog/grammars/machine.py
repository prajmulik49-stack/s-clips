"""machine: motorcycle (spec v3 section 3).

Identity: exactly TWO wheels in line (front and rear, axles along x), a frame carrying a fuel tank and a seat, a front fork with
handlebars on top, a headlight at the front, an engine block and an exhaust pipe. Wheel size, wheelbase, tank/seat shapes, fork rake,
colours and wheel style are sampled; the two-wheel layout is not.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import QUARTER_TURN
from engine.core.params import P
from engine.creative import kit, parts, shapes
from engine.geom.grammar import Built, Grammar, Part, hsv, normalise, register
from engine.geom.xform import rot, translate
from engine.unique.genome import Spec

KINDS = ["motorcycle"]


def _moved(part: Part, m: np.ndarray) -> Part:
    from engine.geom.mesh import transform
    return Part(transform(part.mesh, m), part.material, part.name)


class Machine(Grammar):
    name = "machine"
    required_parts = ("tyre", "frame", "tank", "seat", "fork", "headlight")
    spec = Spec([
        P(KINDS, "kind", w=0.0001),
        P((0.22, 0.34), "wheel_r"), P((0.08, 0.14), "wheel_w", w=0.6), P(["plain", "rim", "hub", "star"], "wheel_style"),
        P((0.8, 1.3), "wheelbase"), P((0.2, 0.34), "tank_h"), P((0.4, 0.65), "tank_l"), P((0.2, 0.4), "seat_l", w=0.7), P((0.0, 1.0), "tank_round", w=0.5),
        P((15.0, 35.0), "rake"), P((0.25, 0.5), "bar_w", w=0.7), P((0.04, 0.08), "light_r", w=0.7), P((0.0, 1.0), "fender", w=0.5), P((0.0, 1.0), "stripe", w=0.5),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P((0.6, 1.0), "sat1", w=0.5), P((0.55, 1.0), "val1", w=0.5), P((0.4, 1.0), "gloss", w=0.5),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        return {"kind": ["motorcycle"]}

    def _build(self, g: dict, word: str) -> Built:
        c1 = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "c1")
        c2 = kit.tint(hsv(g["hue2"], P((0.4, 1.0), "c2.s"), P((0.5, 1.0), "c2.v")), "c2")
        dark = tuple(P((0.1, 0.22), "dk.k") * x + P((0.04, 0.1), "dk.off") for x in c1)
        steel = (P((0.5, 0.62), "st.r"), P((0.52, 0.64), "st.g"), P((0.56, 0.68), "st.b"))
        body_mat = kit.glossy("body.mat") if g["gloss"] > P((0.45, 0.6), "gl.gate") else kit.matte("body.mat")
        wr, ww, L = g["wheel_r"], g["wheel_w"], g["wheelbase"]
        out: list[Part] = []
        zf, zr = L / 2, -L / 2
        for z in (zf, zr):                                   # the two wheels (axles along x)
            for p in parts.wheel(g["wheel_style"], wr, ww, steel, "wheel"):
                out.append(_moved(p, translate(0.0, wr, z)))
        axle_f, axle_r = np.array([0.0, wr, zf]), np.array([0.0, wr, zr])
        head = np.array([0.0, wr * P((2.9, 3.4), "head.y"), zf - L * P((0.12, 0.2), "head.back")])
        # fork: two legs from the handlebar to the front axle, raked
        for sgn in (-1.0, 1.0):
            out.append(Part(shapes.limb(head + [sgn * ww * P((0.5, 0.7), "fork.x"), 0, 0], axle_f + [sgn * ww * P((0.6, 0.8), "fork.x2"), 0, 0], P((0.018, 0.028), "fork.r0"), P((0.016, 0.024), "fork.r1"), steel, "fork"),
                            kit.metal("fork.mat"), "fork"))
        # handlebar + grips
        bw = g["bar_w"]
        top = head + np.array([0.0, wr * P((0.15, 0.3), "bar.up"), -L * P((0.0, 0.04), "bar.back")])
        out.append(Part(shapes.limb(top + [-bw / 2, 0, 0], top + [bw / 2, 0, 0], P((0.014, 0.022), "bar.r"), P((0.014, 0.022), "bar.r2"), steel, "bar"), kit.metal("bar.mat"), "fork"))
        for sgn in (-1.0, 1.0):
            out.append(Part(shapes.capsule_at(top + [sgn * bw / 2, 0, 0], P((0.02, 0.03), "grip.r"), P((0.05, 0.08), "grip.l"), dark, "grip", rot=(0, 0, QUARTER_TURN)), kit.rubber("grip.mat"), "grip"))
        # frame: rear axle -> seat post -> head tube, with a lower rail
        seat_y = wr * P((2.4, 2.9), "seat.y")
        post = np.array([0.0, seat_y, zr * P((0.1, 0.3), "post.z")])
        out.append(Part(shapes.limb(axle_r + [0, 0, 0], post, P((0.032, 0.045), "fr.r0"), P((0.032, 0.045), "fr.r1"), dark, "frame"), kit.metal("fr.mat"), "frame"))
        out.append(Part(shapes.limb(post, head, P((0.035, 0.05), "fr.r2"), P((0.035, 0.05), "fr.r3"), dark, "frame2"), kit.metal("fr2.mat"), "frame"))
        low = np.array([0.0, wr * P((0.9, 1.3), "low.y"), 0.0])
        out.append(Part(shapes.limb(axle_r, low, P((0.02, 0.03), "lr.r0"), P((0.02, 0.03), "lr.r1"), dark, "rail"), kit.metal("rail.mat"), "frame"))
        out.append(Part(shapes.limb(low, head - [0, wr * P((0.352, 0.448), "k72c57"), 0], P((0.02, 0.03), "lr.r2"), P((0.02, 0.03), "lr.r3"), dark, "rail2"), kit.metal("rail2.mat"), "frame"))
        # engine block between the wheels + exhaust
        out.append(Part(shapes.box((0, wr * P((1.0, 1.3), "eng.y"), L * P((-0.02, 0.06), "eng.z")), (ww * P((1.3, 1.7), "eng.w"), wr * P((0.7, 1.0), "eng.h"), L * P((0.2, 0.3), "eng.l")), steel, "engine"), kit.metal("eng.mat"), "engine"))
        for sgn in (-1.0, 1.0):
            if sgn > 0 or P.flag("exh.both"):
                out.append(Part(shapes.capsule_at((sgn * ww * P((1.0, 1.3), "exh.x"), wr * P((0.75, 1.0), "exh.y"), zr * P((0.2, 0.5), "exh.z")), P((0.03, 0.045), "exh.r"), L * P((0.35, 0.5), "exh.l"), steel, "exhaust", rot=(QUARTER_TURN, 0, 0)),
                                kit.metal("exh.mat"), "exhaust"))
        # tank + seat (+ optional fenders)
        tank_c = np.array([0.0, seat_y + g["tank_h"] * P((0.35, 0.5), "tank.up"), L * P((0.02, 0.1), "tank.z")])
        out.append(Part(shapes.ell(tank_c, (ww * P((1.2, 1.6), "tank.w"), g["tank_h"] / 2, g["tank_l"] / 2), c1, "tank", e=(P((0.7, 1.0), "tank.e"), 1.0)), body_mat, "tank"))
        seat_c = np.array([0.0, seat_y + wr * P((0.15, 0.3), "seat.up"), tank_c[2] - g["tank_l"] / 2 - g["seat_l"] / 2 + P((0.0, 0.06), "seat.ov")])
        out.append(Part(shapes.box(seat_c, (ww * P((1.3, 1.7), "seat.w"), wr * P((0.25, 0.4), "seat.h"), g["seat_l"]), dark, "seat", rnd=P((0.4, 0.7), "seat.rnd")), kit.rubber("seat.mat"), "seat"))
        if g["fender"] > P((0.4, 0.6), "fen.gate"):
            for z, nm in ((zf, "fenf"), (zr, "fenr")):
                out.append(Part(shapes.ell((0, wr * P((1.8, 2.1), "fen.y"), z), (ww * P((0.7, 0.9), "fen.w"), wr * P((0.12, 0.2), "fen.h"), wr * P((0.9, 1.2), "fen.l")), c2, nm), body_mat, "fender"))
        # headlight in front of the head tube
        lr = g["light_r"]
        lc = head + np.array([0.0, wr * P((0.0, 0.2), "hl.y"), lr * P((0.7, 1.1), "hl.z")])
        out.append(Part(shapes.blob(lc, lr, (P((0.95, 1.0), "hl.r"), P((0.9, 1.0), "hl.g"), P((0.6, 0.85), "hl.b")), "headlight"), kit.glow("hl.mat"), "headlight"))
        # side-on view (forward = +x): rotate everything a quarter turn about y; the eyes sit on the tank's side facing the camera
        er = g["tank_h"] * P((0.28, 0.4), "eye.k") * g["eye_scale"]
        eye_pos = np.array([tank_c[2], tank_c[1] + g["tank_h"] * P((0.0, 0.1), "eye.up"), ww * P((1.2, 1.6), "tank.w2") * P((0.75, 0.95), "eye.out") + er * P((0.1, 0.3), "eye.sink")])
        out = [_moved(p, rot("y", QUARTER_TURN)) for p in out]
        out, ep, er2, eg, s = normalise(out, eye_pos, er, er * P((2.0, 2.4), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": "motorcycle"})


register(Machine())
__all__ = ["Machine", "KINDS"]
