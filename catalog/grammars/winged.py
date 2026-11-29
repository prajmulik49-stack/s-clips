"""winged: eagle, parrot, butterfly (spec v3 section 3).

Identity per kind. eagle: white head, hooked yellow beak, broad wings (usually spread), fan tail, yellow talons.
parrot: stout body, short deep curved beak, head crest, long tail feathers, bright multi-colour plumage, folded wings.
butterfly: slim 3-part body, two antennae with tips, FOUR large wings (upper pair bigger) that are thin in depth.
Macro genes pick kind-specific structure and proportions; meso/micro sample every size, angle and colour.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, HALF_TURN, QUARTER_TURN, RING_L, RING_S, SEG_L, SEG_M
from engine.core.params import P
from engine.creative import kit, shapes
from engine.creative.recipe import shape_with_recipe
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, normalise, register, vcolor
from engine.geom.xform import translate
from engine.unique.genome import Spec

KINDS = ["eagle", "parrot", "butterfly"]
WING_PATTERNS = ["solid", "spots", "rings", "stripes", "gradient"]
ANY = P.hue([(0.0, 1.0)], "h")


def _wing_base(round_: float, n_lat: int = RING_S, n_lon: int = SEG_M):
    """Unit wing: ellipsoid spanning x in [0, 1] (root at the origin), thin in y, chord along z."""
    from engine.geom.mesh import transform
    return transform(prim.superellipsoid(0.5, 0.5, 0.5, round_, round_, n_lat, n_lon), translate(0.5, 0.0, 0.0))


class Winged(Grammar):
    name = "winged"
    required_parts = ("body", "head", "wing")
    spec = Spec([
        P(KINDS, "kind", w=0.0001),
        P((0.7, 1.2), "b_h"), P((0.5, 0.9), "b_w"), P((0.7, 1.0), "round", w=0.5), P((0.0, 1.0), "recipe_strength", w=0.5),
        P((0.3, 0.6), "h_size"), P((0.7, 1.4), "span"), P((0.3, 0.7), "chord"), P((0.0, 1.0), "spread"), P((0.3, 0.9), "wing_thick", w=0.5),
        P((0.3, 1.1), "tail_len", w=0.8), P((3, 6), "tail_n", integer=True, w=0.5), P((0.0, 1.0), "tail_fan", w=0.5),
        P((0.5, 1.0), "beak", w=0.7), P((0.2, 0.5), "leg_len", w=0.5), P((0.0, 1.0), "crest", w=0.6),
        P((0.5, 1.0), "w2_ratio", w=0.6), P((0.0, 1.0), "fold", w=0.6), P((0.3, 1.0), "antenna", w=0.5), P((0.0, 1.0), "abdomen", w=0.5),
        P(WING_PATTERNS, "pattern"), P((2.0, 6.0), "pat_scale", w=0.5), P((0.3, 0.9), "pat_amount", w=0.4),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P.hue([(0.0, 1.0)], "hue3"),
        P((0.4, 1.0), "sat1", w=0.6), P((0.4, 1.0), "val1", w=0.6), P((0.5, 1.0), "sat2", w=0.4), P((0.5, 1.0), "val2", w=0.4),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        kind = word if word in KINDS else "parrot"
        r: dict = {"kind": [kind]}
        if kind == "eagle":
            r.update({"hue1": P.hue([(0.06, 0.1, 3), (0.08, 0.12, 1)], "h"), "sat1": P((0.45, 0.8), "x"), "val1": P((0.25, 0.55), "x"), "spread": P((0.45, 1.0), "x"),
                      "span": P((1.0, 1.4), "x"), "beak": P((0.6, 1.0), "x"), "pattern": ["solid", "gradient", "stripes"], "tail_n": P((4, 6), "x"),
                      "hue2": P.hue([(0.0, 0.03, 1), (0.95, 1.0, 1)], "h")})
        elif kind == "parrot":
            r.update({"spread": P((0.0, 0.3), "x"), "tail_len": P((0.7, 1.1), "x"), "crest": P((0.4, 1.0), "x"), "sat1": P((0.7, 1.0), "x"), "val1": P((0.75, 1.0), "x"),
                      "b_h": P((0.9, 1.2), "x"), "span": P((0.7, 1.0), "x"), "hue1": P.hue([(0.0, 0.04, 2), (0.25, 0.4, 2), (0.55, 0.62, 2), (0.12, 0.17, 1)], "h")})
        else:
            r.update({"pattern": ["rings", "spots", "gradient", "stripes"], "span": P((0.9, 1.4), "x"), "chord": P((0.45, 0.7), "x"), "sat1": P((0.7, 1.0), "x"),
                      "val1": P((0.8, 1.0), "x"), "antenna": P((0.5, 1.0), "x"), "fold": P((0.0, 0.7), "x")})
        return r

    # ── shared colour handling ───────────────────────────────────────────────
    def _build(self, g: dict, word: str) -> Built:
        kind = g["kind"]
        c1 = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "c1")
        c2 = kit.tint(hsv(g["hue2"], g["sat2"], g["val2"]), "c2")
        c3 = kit.tint(hsv(g["hue3"], P((0.5, 1.0), "c3.s"), P((0.7, 1.0), "c3.v")), "c3")
        return self._butterfly(g, c1, c2, c3, word) if kind == "butterfly" else self._bird(g, kind, c1, c2, c3, word)

    # ── birds ────────────────────────────────────────────────────────────────
    def _bird(self, g: dict, kind: str, c1, c2, c3, word: str) -> Built:
        eagle = kind == "eagle"
        leg_h = g["leg_len"] * P((0.8, 1.1), "leg.k")
        bh, bw = g["b_h"], g["b_w"]
        body_c = np.array([0.0, leg_h + bh / 2, 0.0])
        body = prim.superellipsoid(1, 1, 1, g["round"], g["round"], RING_L, SEG_L)
        body, _r = shape_with_recipe(body, ["bend", "taper", "inflate", "squash"], "body.recipe", g["recipe_strength"] * P((0.1, 0.3), "recipe.k"), [1])
        body = kit.put(body, body_c, (P((-6.0, 2.0), "body.pitch"), 0, 0), (bw / 2, bh / 2, bw / 2 * P((0.85, 1.1), "body.d")), "body", P((0.0, 1.0), "body.jam"))
        belly = tuple(min(1.0, c * P((0.4, 0.7), "belly.mix") + P((0.3, 0.45), "belly.lift")) for c in c1)
        fn = shapes.pattern("gradient", c1, belly, 1.0, P((0.5, 0.9), "bd.amt"), leg_h + bh, "bodypat")
        vcolor(body, fn)
        hs = g["h_size"] * bh
        head_c = np.array([0.0, leg_h + bh * P((0.9, 1.0), "head.y") + hs * P((0.2, 0.4), "head.up"), bw * P((0.05, 0.15), "head.z")])
        head_rgb = (P((0.93, 0.98), "hw.r"), P((0.93, 0.98), "hw.g"), P((0.9, 0.97), "hw.b")) if eagle else c2 if P.flag("head.alt") else c1
        out = [Part(body, kit.matte("body.mat"), "body"),
               Part(shapes.ell(head_c, (hs / 2, hs / 2 * P((0.9, 1.1), "head.h"), hs / 2 * P((0.95, 1.15), "head.d")), head_rgb, "head"), kit.matte("head.mat"), "head")]
        # beak: forward cone (+ hook for the eagle, deeper and curved for the parrot)
        bl = hs * g["beak"] * (P((0.7, 1.0), "beak.len") if eagle else P((0.5, 0.75), "beak.len"))
        beak_rgb = tuple(kit.tint(hsv(P((0.11, 0.14), "bk.h"), P((0.7, 0.95), "bk.s"), P((0.8, 1.0), "bk.v")), "bk.c")) if eagle else kit.tint(hsv(P((0.03, 0.14), "bk.h2"), P((0.25, 0.9), "bk.s2"), P((0.75, 1.0), "bk.v2")), "bk.c2")
        bz = head_c[2] + hs / 2 * P((0.8, 0.95), "beak.z")
        by = head_c[1] - hs * P((0.0, 0.12), "beak.drop")
        up = shapes.cone_at((0, 0, 0), hs * (P((0.2, 0.28), "beak.r") if eagle else P((0.3, 0.4), "beak.r")), bl, beak_rgb, "beak", rot=(QUARTER_TURN, 0, 0))
        out.append(Part(kit.put(up, (0, by, bz), (0, 0, 0), (1, 1, 1), "beak.put", 0.0), kit.glossy("beak.mat"), "beak"))
        tip = shapes.cone_at((0, 0, 0), hs * P((0.08, 0.12), "hook.r"), bl * P((0.3, 0.45), "hook.l"), beak_rgb, "hook", rot=(HALF_TURN, 0, 0))
        out.append(Part(kit.put(tip, (0, by - hs * P((0.0, 0.04), "hook.dy"), bz + bl * P((0.7, 0.9), "hook.z")), (0, 0, 0), (1, 1, 1), "hook.put", 0.0), kit.glossy("hook.mat"), "beak"))
        # wings
        wl, wc = g["span"] * (bw + bh) * P((0.4, 0.5), "wing.len.k"), g["chord"] * bh
        hang, lift = P((-85.0, -65.0), "w.hang"), P((25.0, 40.0), "w.lift")
        theta = hang + (lift - hang) * g["spread"]
        facing = g["spread"] > P((0.35, 0.45), "w.face")                       # spread wings face the viewer, folded ones lie along the body
        sh_y = leg_h + bh * P((0.62, 0.74), "shoulder.y")
        wing_dark = tuple(P((0.45, 0.75), "wing.dk") * x for x in c1)
        for side in (-1.0, 1.0):
            wing_rgb = c1 if eagle else c3 if P.flag("wing.alt") else c1
            tip_rgb = wing_dark if eagle else c2 if P.flag("wing.tipc") else c3
            thin = wc * g["wing_thick"] * P((0.2, 0.35), "wing.th")
            scl = (side * wl, wc, thin) if facing else (side * wl, thin, wc)
            m = kit.put(_wing_base(P((0.75, 1.0), "wing.e")), (side * bw / 2 * P((0.85, 1.0), "sh.x"), sh_y, bw * P((0.0, 0.08), "sh.z")), (0, 0, side * theta + P((-5.0, 5.0), "wing.j")), scl, "wing", 1.0)
            vcolor(m, shapes.pattern("gradient", wing_rgb, tip_rgb, 1.0, P((0.3, 0.7), "wing.grad"), wl, "wingpat"))
            out.append(Part(m, kit.matte("wing.mat"), "wing"))
            nf = P((3, 5), "prim.n", integer=True) if eagle else 0
            for i in range(nf):
                a = side * (theta + P((-12.0, 12.0), "prim.a") + (i - nf / 2) * P((6.0, 12.0), "prim.fan"))
                f = kit.put(_wing_base(P((0.8, 1.0), "prim.e")), (side * (bw / 2 + wl * P((0.78, 0.9), "prim.x")) * np.cos(np.radians(theta)),
                                                                     sh_y + wl * np.sin(np.radians(theta)) * P((0.78, 0.9), "prim.y"), bw * P((0.0, 0.08), "prim.z0")),
                            (0, 0, a), (side * wl * P((0.28, 0.4), "prim.len"), wc * P((0.2, 0.3), "prim.w"), thin), "prim", 1.0)
                out.append(Part(f.colored(wing_dark), kit.matte("prim.mat"), "wing"))
        # tail fan
        tn, tl = g["tail_n"], g["tail_len"] * bh * P((0.5, 0.8), "tail.k")
        tail_rgb = (P((0.9, 0.98), "tl.w"),) * 3 if eagle else c2
        for i in range(tn):
            a = (i - (tn - 1) / 2) * P((6.0, 16.0), "tail.fan") * (0.5 + g["tail_fan"])
            f = kit.put(prim.superellipsoid(0.5, 0.5, 0.5, P((0.8, 1.0), "tail.e"), P((0.8, 1.0), "tail.e2"), RING_S, SEG_M), (0, leg_h + bh * P((0.15, 0.3), "tail.y"), -bw * P((0.4, 0.5), "tail.z") - tl / 2),
                        (P((-8.0, 4.0), "tail.pitch") if not eagle else 0.0, a, 0), (bw * P((0.14, 0.2), "tail.w"), bh * P((0.04, 0.07), "tail.th"), tl), "tail", 1.0)
            out.append(Part(kit.painted(f, tail_rgb if i % 2 == 0 else c3 if not eagle else tail_rgb, "tail.c"), kit.matte("tail.mat"), "tail"))
        # crest (parrot)
        if not eagle and g["crest"] > P((0.3, 0.45), "crest.gate"):
            cn = P((3, 5), "crest.n", integer=True)
            for i in range(cn):
                a = (i - (cn - 1) / 2) * P((10.0, 20.0), "crest.fan")
                cr = shapes.cone_at((0, 0, 0), hs * P((0.08, 0.12), "crest.r"), hs * P((0.5, 0.9), "crest.h") * g["crest"], c3, "crest", rot=(-P((10.0, 35.0), "crest.back"), 0, a))
                out.append(Part(kit.put(cr, (0, head_c[1] + hs / 2 * P((0.8, 0.95), "crest.y"), head_c[2] - hs * P((0.0, 0.15), "crest.z")), (0, 0, 0), (1, 1, 1), "crest.put", 0.0), kit.matte("crest.mat"), "crest"))
        # legs + feet
        leg_rgb = kit.tint(hsv(P((0.11, 0.14), "lg.h"), P((0.6, 0.9), "lg.s"), P((0.75, 1.0), "lg.v")), "lg.c") if eagle else kit.tint(hsv(P((0.0, 0.1), "lg.h2"), P((0.0, 0.3), "lg.s2"), P((0.4, 0.8), "lg.v2")), "lg.c2")
        for side in (-1.0, 1.0):
            lx = side * bw * P((0.18, 0.26), "leg.x")
            out.append(Part(shapes.capsule_at((lx, leg_h / 2, 0.0), P((0.025, 0.04), "leg.r"), max(leg_h - P((0.03, 0.07), "leg.sink"), P((0.01, 0.03), "leg.min")), leg_rgb, "leg"), kit.matte("leg.mat"), "leg"))
            out.append(Part(shapes.ell((lx, P((0.015, 0.03), "foot.y"), bw * P((0.1, 0.16), "foot.z")), (bw * P((0.09, 0.13), "foot.w"), P((0.02, 0.035), "foot.h"), bw * P((0.18, 0.26), "foot.l")), leg_rgb, "foot"),
                            kit.matte("foot.mat"), "foot"))
        eye_r = hs * P((0.15, 0.2), "eye.k") * g["eye_scale"]
        eye_pos = np.array([0.0, head_c[1] + hs * P((0.08, 0.2), "eye.up"), head_c[2] + hs / 2 * P((0.8, 0.9), "eye.out")])
        out, ep, er, eg, s = normalise(out, eye_pos, eye_r, eye_r * P((1.9, 2.3), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": kind})

    # ── butterfly ────────────────────────────────────────────────────────────
    def _butterfly(self, g: dict, c1, c2, c3, word: str) -> Built:
        dark = tuple(P((0.08, 0.2), "dark.k") * x for x in c1)
        bh = g["b_h"]
        thorax_c = np.array([0.0, 0.0, 0.0])
        out: list[Part] = []
        body_rgb = kit.tint(hsv(g["hue2"], P((0.2, 0.7), "bd.s"), P((0.2, 0.5), "bd.v")), "bd.c")
        out.append(Part(shapes.ell(thorax_c, (bh * P((0.1, 0.14), "th.r"), bh * P((0.16, 0.22), "th.h"), bh * P((0.1, 0.14), "th.d")), body_rgb, "thorax"), kit.matte("th.mat"), "body"))
        ab_len = bh * (P((0.35, 0.5), "ab.len") + P((0.1, 0.3), "ab.k") * g["abdomen"])
        out.append(Part(shapes.ell((0, -bh * P((0.16, 0.22), "ab.y") - ab_len / 2, 0), (bh * P((0.07, 0.1), "ab.r"), ab_len / 2, bh * P((0.07, 0.1), "ab.d")), body_rgb, "abdomen"), kit.matte("ab.mat"), "body"))
        hs = bh * P((0.12, 0.18), "head.r")
        head_c = np.array([0.0, bh * P((0.2, 0.26), "head.y") + hs, bh * P((0.02, 0.06), "head.z")])
        out.append(Part(shapes.ell(head_c, (hs, hs, hs), body_rgb, "head"), kit.matte("head.mat"), "head"))
        # antennae
        for side in (-1.0, 1.0):
            tip = head_c + np.array([side * bh * P((0.22, 0.4), "an.x") * g["antenna"], bh * P((0.35, 0.55), "an.y") * g["antenna"], bh * P((0.0, 0.08), "an.z")])
            out.append(Part(shapes.limb(head_c + [0, hs * P((0.5, 0.7), "an.root"), 0], tip, bh * P((0.012, 0.02), "an.r"), bh * P((0.008, 0.012), "an.r2"), body_rgb, "antenna", bow=P((-0.15, 0.15), "an.bow")), kit.matte("an.mat"), "antenna"))
            out.append(Part(shapes.blob(tip, bh * P((0.025, 0.045), "an.tip"), body_rgb, "antip"), kit.matte("antip.mat"), "antenna"))
        # four wings: upper pair larger; a thin ellipsoid each, tilted, V-folded toward the viewer
        ww = g["span"] * bh * P((0.55, 0.75), "w.k")
        wh = g["chord"] * bh * P((1.3, 1.7), "w.h")
        fold = g["fold"] * P((10.0, 40.0), "fold.a")
        seed = P((1, 9999), "wing.seed", integer=True)
        spots_n = P((2.0, 4.0), "spots.n")
        spot_r, stripe_cut = P((0.25, 0.35), "spot.r"), P((0.1, 0.3), "stripe.cut")
        w2_dep = P((0.6, 0.8), "w2.dep")

        def wing_fn(w0, h0, up):
            def fn(pos, nrm):
                lx, ly = pos[:, 0] / max(w0, EPS), (pos[:, 1] - up) / max(h0, EPS)
                rad = np.sqrt(lx ** 2 + ly ** 2)
                rgb = np.tile(np.array(c1), (len(pos), 1))
                rgb = rgb * (1 - np.clip(rad * P((0.3, 0.6), "w.grad"), 0, 1))[:, None] + np.array(c2) * np.clip(rad * P((0.3, 0.6), "w.grad2"), 0, 1)[:, None]
                if g["pattern"] in ("rings", "spots"):
                    q = np.stack([lx, ly, np.zeros_like(lx)], 1) * g["pat_scale"]
                    loc = q - np.floor(q) - 0.5
                    on = (hash3(np.floor(q), seed) > 1 - g["pat_amount"]) & (np.linalg.norm(loc, axis=1) < spot_r)
                    rgb = np.where(on[:, None], np.array(c3), rgb)
                if g["pattern"] == "stripes":
                    rgb = np.where((np.sin(np.arctan2(ly, lx) * spots_n * 2) > stripe_cut)[:, None], np.array(c3), rgb)
                edge = rad > P((0.82, 0.9), "w.edge")
                return np.where(edge[:, None], np.array(dark), rgb)
            return fn
        for pair, (scale_k, up_k, tilt) in enumerate(((1.0, P((0.4, 0.6), "w.upk"), P((15.0, 35.0), "w.tilt")), (g["w2_ratio"] * P((0.7, 0.9), "w2.k"), -P((0.4, 0.5), "w2.upk"), -P((15.0, 35.0), "w2.tilt")))):
            for side in (-1.0, 1.0):
                w0, h0 = ww * scale_k, wh * scale_k * (w2_dep if pair else 1.0)
                m = kit.put(_wing_base(P((0.75, 0.95), "w.e"), RING_L, SEG_L), (0, 0, 0), (QUARTER_TURN, 0, 0), (side * w0, h0 * 2 * P((0.08, 0.14), "w.thin"), h0), f"wing{pair}", 0.0)
                m = kit.put(m, (side * bh * P((0.06, 0.1), "w.root"), bh * up_k * P((0.1, 0.2), "w.up") * (1 - 2 * pair), 0.0), (0, side * fold, side * tilt), (1, 1, 1), f"wingp{pair}", 1.0)
                vcolor(m, wing_fn(w0, h0, 0.0))
                out.append(Part(m, kit.matte("wing.mat"), "wing"))
        eye_r = hs * P((0.3, 0.42), "eye.k") * g["eye_scale"]
        eye_pos = np.array([0.0, head_c[1] + hs * P((0.0, 0.2), "eye.up"), head_c[2] + hs * P((0.7, 0.85), "eye.out")])
        out, ep, er, eg, s = normalise(out, eye_pos, eye_r, eye_r * P((2.0, 2.4), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": "butterfly"})


register(Winged())
__all__ = ["Winged", "KINDS"]
