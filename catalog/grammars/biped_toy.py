"""biped_toy: kangaroo (spec v3 section 3) - upright two-legged toy animals.

Identity (kangaroo): an upright leaning body, HUGE hind legs with long feet, a thick tapering tail that reaches the ground behind,
small forearms held in front, tall upright ears, a long muzzle with a dark nose, and a belly pouch (sometimes with a joey peeking out).
Every proportion, lean, ear size, tail curve, pouch and colour is sampled.
"""
from __future__ import annotations

import numpy as np

from engine.core.params import P
from engine.creative import kit, shapes
from engine.geom.grammar import Built, Grammar, Part, hsv, normalise, register, vcolor
from engine.unique.genome import Spec

KINDS = ["kangaroo"]


class BipedToy(Grammar):
    name = "biped_toy"
    required_parts = ("body", "head", "tail")
    spec = Spec([
        P(KINDS, "kind", w=0.0001),
        P((0.55, 0.8), "b_h"), P((0.34, 0.5), "b_w"), P((0.3, 0.45), "b_d"), P((10.0, 30.0), "lean"), P((0.0, 1.0), "recipe_strength", w=0.4),
        P((0.26, 0.36), "h_size"), P((0.3, 0.6), "snout"), P((0.3, 0.55), "ear_l"), P((0.0, 1.0), "ear_tilt", w=0.5),
        P((0.4, 0.6), "thigh"), P((0.35, 0.55), "shin"), P((0.2, 0.32), "foot"), P((0.7, 1.1), "tail_l"), P((0.0, 1.0), "tail_curve", w=0.6),
        P((0.18, 0.3), "arm_l", w=0.6), P((0.0, 1.0), "pouch", w=0.5), P((0.0, 1.0), "joey", w=0.4), P((0.0, 1.0), "belly", w=0.5),
        P.hue([(0.0, 1.0)], "hue1"), P((0.2, 0.7), "sat1", w=0.6), P((0.4, 0.9), "val1", w=0.6), P.hue([(0.0, 1.0)], "hue2"), P((0.3, 0.8), "sat2", w=0.4), P((0.3, 0.8), "val2", w=0.4),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        return {"kind": ["kangaroo"], "hue1": P.hue([(0.05, 0.1, 4), (0.0, 0.04, 1)], "h"), "sat1": P((0.25, 0.65), "x"), "val1": P((0.4, 0.85), "x")}

    def _build(self, g: dict, word: str) -> Built:
        fur = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "fur")
        fur2 = kit.tint(hsv(g["hue2"], g["sat2"], g["val2"]), "fur2")
        belly = tuple(min(1.0, c * P((0.35, 0.55), "belly.mix") + P((0.4, 0.55), "belly.lift")) for c in fur)
        dark = (P((0.08, 0.16), "dk.r"), P((0.05, 0.1), "dk.g"), P((0.05, 0.1), "dk.b"))
        bh, bw, bd = g["b_h"], g["b_w"], g["b_d"]
        lean = g["lean"]
        hip = np.array([0.0, g["foot"] * P((0.12, 0.18), "ankle.y") + g["shin"] * P((0.8, 0.95), "shin.k"), -bd * P((0.0, 0.2), "hip.z")])
        body_c = np.array([0.0, hip[1] + bh * P((0.38, 0.46), "body.y"), bd * P((0.1, 0.25), "body.z")])
        body = shapes.ell(body_c, (bw / 2, bh / 2, bd / 2), fur, "body", e=(P((0.8, 1.0), "b.e"), 1.0), rot=(lean, 0, 0))
        vcolor(body, shapes.pattern("gradient", fur, belly, 1.0, g["belly"] * P((0.5, 0.9), "bg.k"), hip[1] + bh, "bodypat"))
        out = [Part(body, kit.matte("body.mat"), "body")]
        out.append(Part(shapes.ell(body_c + [0, -bh * P((0.0, 0.1), "bl.y"), bd * P((0.28, 0.4), "bl.z")], (bw * P((0.3, 0.38), "bl.w"), bh * P((0.34, 0.42), "bl.h"), bd * P((0.18, 0.28), "bl.d")), belly, "belly", rot=(lean, 0, 0)), kit.matte("bl.mat"), "belly"))
        # pouch (+ joey)
        if g["pouch"] > P((0.3, 0.5), "pouch.gate"):
            pc = body_c + np.array([0.0, -bh * P((0.05, 0.15), "pch.y"), bd * P((0.4, 0.5), "pch.z")])
            out.append(Part(shapes.ell(pc, (bw * P((0.22, 0.3), "pch.w"), bh * P((0.12, 0.18), "pch.h"), bd * P((0.1, 0.16), "pch.d")), tuple(P((0.7, 0.85), "pch.k") * x for x in fur), "pouch"), kit.matte("pch.mat"), "pouch"))
            if g["joey"] > P((0.4, 0.6), "joey.gate"):
                out.append(Part(shapes.blob(pc + [0, bh * P((0.08, 0.14), "jy.y"), bd * P((0.05, 0.1), "jy.z")], bw * P((0.1, 0.14), "jy.r"), belly, "joey"), kit.matte("jy.mat"), "joey"))
        # neck/head: leaning forward, long muzzle, tall ears
        hs = g["h_size"]
        head_c = body_c + np.array([0.0, bh * P((0.52, 0.6), "head.y") + hs * P((0.1, 0.3), "head.up"), bd * P((0.35, 0.55), "head.z") + np.sin(np.radians(lean)) * bh * P((0.264, 0.336), "k57c169")])
        out.append(Part(shapes.ell(head_c, (hs * P((0.4, 0.5), "head.w"), hs * P((0.5, 0.6), "head.h"), hs * P((0.5, 0.6), "head.d")), fur, "head"), kit.matte("head.mat"), "head"))
        sn = g["snout"]
        out.append(Part(shapes.ell(head_c + [0, -hs * P((0.12, 0.2), "sn.y"), hs * P((0.4, 0.55), "sn.z")], (hs * P((0.2, 0.28), "sn.w"), hs * P((0.2, 0.28), "sn.h"), hs * (P((0.264, 0.336), "k60c173") + P((0.528, 0.672), "k60c179") * sn) * P((0.8, 1.0), "sn.l")), belly, "snout"), kit.matte("sn.mat"), "snout"))
        out.append(Part(shapes.blob(head_c + [0, -hs * P((0.1, 0.18), "nz.y"), hs * (P((0.484, 0.616), "k61c85") + P((0.528, 0.672), "k61c92") * sn) * P((0.8, 0.95), "nz.z")], hs * P((0.08, 0.12), "nz.r"), dark, "nose"), kit.glossy("nz.mat"), "nose"))
        for sgn in (-1.0, 1.0):
            out.append(Part(shapes.ell(head_c + [sgn * hs * P((0.2, 0.3), "ear.x"), hs * P((0.55, 0.7), "ear.y") + g["ear_l"] * hs * 0.5, -hs * P((0.0, 0.15), "ear.z")],
                                       (hs * P((0.1, 0.15), "ear.w"), g["ear_l"] * hs * P((1.2, 1.5), "ear.l"), hs * P((0.05, 0.08), "ear.d")), fur2 if P.flag("ear.alt") else fur, "ear",
                                       rot=(0, 0, -sgn * (P((6.0, 12.0), "ear.t") + g["ear_tilt"] * P((6.0, 16.0), "ear.t2")))), kit.matte("ear.mat"), "ear"))
        # forearms
        for sgn in (-1.0, 1.0):
            sh = body_c + np.array([sgn * bw * P((0.45, 0.55), "arm.x"), bh * P((0.15, 0.3), "arm.y"), bd * P((0.3, 0.45), "arm.z")])
            hand = sh + np.array([sgn * bw * P((0.05, 0.12), "arm.hx"), -g["arm_l"] * P((0.5, 0.8), "arm.dy"), g["arm_l"] * P((0.7, 1.0), "arm.dz")])
            out.append(Part(shapes.limb(sh, hand, bw * P((0.1, 0.14), "arm.r0"), bw * P((0.07, 0.1), "arm.r1"), fur, "arm", bow=P((-0.1, 0.1), "arm.bow")), kit.matte("arm.mat"), "arm"))
            out.append(Part(shapes.blob(hand, bw * P((0.08, 0.11), "hand.r"), fur2, "hand"), kit.matte("hand.mat"), "arm"))
        # huge hind legs: thigh, shin, long foot
        for sgn in (-1.0, 1.0):
            h0 = hip + np.array([sgn * bw * P((0.42, 0.52), "leg.x"), 0.0, 0.0])
            knee = h0 + np.array([sgn * bw * P((0.0, 0.08), "knee.x"), -g["thigh"] * P((0.45, 0.6), "knee.dy"), g["thigh"] * P((0.5, 0.7), "knee.dz")])
            ankle = np.array([h0[0], g["foot"] * P((0.12, 0.18), "ankle.y2"), knee[2] - g["shin"] * P((0.3, 0.5), "ankle.dz")])
            out.append(Part(shapes.ell(h0 + (knee - h0) / 2, (bw * P((0.26, 0.34), "th.r"), g["thigh"] * P((0.34, 0.44), "th.l"), bw * P((0.24, 0.32), "th.r2")), fur, "thigh", rot=(P((20.0, 40.0), "th.rot"), 0, 0)), kit.matte("th.mat"), "leg"))
            out.append(Part(shapes.limb(knee, ankle, bw * P((0.14, 0.2), "sh.r0"), bw * P((0.09, 0.13), "sh.r1"), fur, "shin"), kit.matte("sh.mat"), "leg"))
            out.append(Part(shapes.ell(ankle + [0, -g["foot"] * P((0.0, 0.05), "ft.y"), g["foot"] * P((0.35, 0.5), "ft.z")], (bw * P((0.14, 0.2), "ft.w"), g["foot"] * P((0.12, 0.18), "ft.h"), g["foot"] * P((0.55, 0.7), "ft.l")), fur2, "foot"), kit.matte("ft.mat"), "foot"))
        # tail: thick, tapering, curving to the ground behind (and a little up at the tip)
        tl = g["tail_l"]
        root = body_c + np.array([0.0, -bh * P((0.35, 0.45), "tail.y0"), -bd * P((0.45, 0.6), "tail.z0")])
        tip = np.array([0.0, g["foot"] * P((0.1, 0.2), "tail.tipy") + g["tail_curve"] * tl * P((0.0, 0.2), "tail.up"), root[2] - tl * P((0.8, 1.0), "tail.reach")])
        mid1, mid2 = root + (tip - root) * P((0.3, 0.4), "tail.m1") + [0, -tl * P((0.0, 0.08), "tail.s1"), 0], root + (tip - root) * P((0.65, 0.75), "tail.m2") + [0, -tl * P((0.0, 0.1), "tail.s2"), 0]
        out.append(Part(shapes.chain(np.array([root, mid1, mid2, tip]), bw * P((0.26, 0.34), "tail.r0"), bw * P((0.04, 0.07), "tail.r1"), fur, "tail"), kit.matte("tail.mat"), "tail"))
        er = hs * P((0.14, 0.2), "eye.k") * g["eye_scale"]
        return self._done(out, head_c + np.array([0.0, hs * P((0.08, 0.2), "eye.up"), hs * P((0.38, 0.46), "eye.out")]), er, g, word)

    def _done(self, out, eye_pos, er, g, word) -> Built:
        out, ep, er2, eg, s = normalise(out, np.asarray(eye_pos, np.float64), er, er * P((1.9, 2.3), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": "kangaroo"})


register(BipedToy())
__all__ = ["BipedToy", "KINDS"]
