"""generic_toy: the fallback for any word without a dedicated grammar (the lexicon never fails). A friendly toy creature or thing:
a body (superellipsoid + operator recipe), optionally a head, legs or wheels or a base, ears, tail, horns, spikes, a stem/leaf for
food. The lexicon *category* only narrows which structures are allowed (animals get legs/ears/tails, vehicles get wheels, food
gets a stem and leaf, ...); every proportion, colour and pattern is a sampled parameter, so two builds never match.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, QUAD, RING_L, RING_M, RING_S, SEG_L, SEG_M
from engine.core.params import P
from engine.creative import kit, parts
from engine.creative.recipe import shape_with_recipe
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, normalise, register, vcolor
from engine.unique.genome import Spec

PLANS = ["creature", "blob", "tall", "wheeled", "based"]
EARS = ["pointy", "round", "long", "small_round", "tall_pointy", "big_round"]
TAILS = ["thin_tuft", "curly", "bushy", "pom", "long"]
PATTERNS = ["solid", "stripes", "spots", "gradient", "patches"]
CATEGORY_PLANS = {
    "animal": ["creature"], "person": ["creature", "tall"], "vehicle": ["wheeled"], "food": ["blob", "based"], "nature": ["blob", "tall", "based"],
    "instrument": ["tall", "based"], "object": ["based", "blob", "tall"],
}


def _category(word: str) -> str:
    from engine.lexicon import load_lexicon, norm
    e = load_lexicon().by_word.get(norm(word))
    return e.category if e else "object"


class GenericToy(Grammar):
    name = "generic_toy"
    required_parts = ("body",)
    spec = Spec([
        P(PLANS, "plan", w=1.2), P((0.8, 1.4), "b_h"), P((0.7, 1.3), "b_w"), P((0.7, 1.5), "b_len", w=0.8), P((0.6, 1.0), "round"),
        P((-0.3, 0.35), "taper", w=0.7), P((0.0, 1.0), "recipe_strength", w=0.6),
        P((0.35, 0.7), "h_size", w=0.8), P((0.8, 1.2), "h_wide", w=0.5), P((0.0, 1.0), "head_on", w=0.4),
        P((0.15, 0.5), "leg_len", w=0.8), P((0.05, 0.1), "leg_thick", w=0.6), P([0, 2, QUAD], "legs", w=0.7),
        P(EARS, "ear_type"), P((0.2, 0.45), "ear_size", w=0.6), P((0.0, 1.0), "ears_on", w=0.4),
        P(TAILS, "tail_type", w=0.8), P((0.2, 0.5), "tail_len", w=0.5), P((0.0, 1.0), "tail_up", w=0.4),
        P((0.0, 1.0), "spikes", w=0.5), P((3, 7), "spike_n", integer=True, w=0.4), P((0.1, 0.28), "spike_h", w=0.4),
        P(["none", "short", "long"], "horn", w=0.6), P(["stick", "curved", "twig", "knob"], "stem", w=0.5), P((1, 3), "leaves", integer=True, w=0.4),
        P(["plain", "rim", "hub", "star"], "wheel_style", w=0.5), P((0.12, 0.24), "wheel_r", w=0.5),
        P(PATTERNS, "pattern"), P((2.0, 8.0), "pat_scale", w=0.5), P((0.3, 0.9), "pat_amount", w=0.4),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P((0.5, 1.0), "sat1", w=0.5), P((0.65, 1.0), "val1", w=0.5),
        P((0.4, 1.0), "sat2", w=0.4), P((0.7, 1.0), "val2", w=0.4),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        cat = _category(word)
        r: dict = {"plan": CATEGORY_PLANS.get(cat, CATEGORY_PLANS["object"])}
        if cat == "animal":
            r.update({"legs": [2, QUAD, QUAD], "head_on": P((0.6, 1.0), "x"), "ears_on": P((0.5, 1.0), "x"), "spikes": P((0.0, 0.5), "x")})
        elif cat == "person":
            r.update({"legs": [2], "head_on": P((0.8, 1.0), "x"), "tail_len": P((0.2, 0.3), "x"), "ears_on": P((0.0, 0.3), "x")})
        elif cat in ("food", "nature"):
            r.update({"legs": [0], "head_on": P((0.0, 0.3), "x"), "ears_on": P((0.0, 0.2), "x")})
        else:
            r.update({"head_on": P((0.0, 0.5), "x"), "ears_on": P((0.0, 0.4), "x")})
        return r

    def _build(self, g: dict, word: str) -> Built:
        cat = _category(word)
        plan = g["plan"]
        c1 = np.array(kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "c1"))
        c2 = np.array(kit.tint(hsv(g["hue2"], g["sat2"], g["val2"]), "c2"))
        bh, bw, bl = g["b_h"] * (P((1.2, 1.5), "tall.k") if plan == "tall" else 1.0), g["b_w"], g["b_len"] if plan in ("creature", "wheeled") else g["b_w"]
        legs = g["legs"] if plan == "creature" else 0
        lift = g["leg_len"] if legs else (g["wheel_r"] * P((1.0, 1.3), "lift.k") if plan == "wheeled" else 0.0)
        body = prim.superellipsoid(1, 1, 1, g["round"], g["round"], RING_L, SEG_L)
        body, _r = shape_with_recipe(body, ["bend", "taper", "inflate", "squash", "twist"], "body.recipe", g["recipe_strength"] * P((0.1, 0.4), "recipe.k"), [1])
        body_c = np.array([0.0, lift + bh / 2, 0.0])
        body = kit.put(body, body_c, (0, 0, 0), (bw / 2, bh / 2, bl / 2), "body", P((0.0, 1.0), "body.jam"))
        pat, amt, sc = g["pattern"], g["pat_amount"], g["pat_scale"]
        seeds = [P((1, 9999), f"pat.seed{i}", integer=True) for i in range(2)]
        stripe_w, spot_cut, spot_r, patch_cut = P((0.35, 0.55), "stripe.w"), P((0.5, 0.62), "spot.cut"), P((0.28, 0.36), "spot.r"), P((0.45, 0.65), "patch.cut")
        top = max(lift + bh, EPS)

        def pattern(pos, nrm):
            rgb = np.tile(c1, (len(pos), 1))
            if pat == "stripes":
                sv = 0.5 + 0.5 * np.sin(pos[:, 1] * sc * 2.0 + seeds[0])
                rgb = np.where((sv > 1.0 - stripe_w * amt)[:, None], c2, rgb)
            elif pat == "spots":
                q = pos * sc
                loc = q - np.floor(q) - 0.5
                rgb = np.where(((hash3(np.floor(q), seeds[1]) > 1 - spot_cut * amt) & (np.linalg.norm(loc, axis=1) < spot_r))[:, None], c2, rgb)
            elif pat == "gradient":
                u = np.clip(pos[:, 1] / top, 0, 1)[:, None]
                rgb = rgb * (1 - u * amt) + c2 * (u * amt)
            elif pat == "patches":
                rgb = np.where((prim.value_noise3(pos * sc * 0.5, seeds[1]) > patch_cut - amt * stripe_w)[:, None], c2, rgb)
            return rgb

        vcolor(body, pattern)
        out: list[Part] = [Part(body, kit.matte("body.mat"), "body")]
        head_c, hs = None, 0.0
        if g["head_on"] > P((0.45, 0.55), "head.gate") and plan in ("creature", "tall", "blob", "based"):
            hs = g["h_size"] * bh
            head_c = np.array([0.0, lift + bh * P((0.62, 0.72), "head.rise") + hs * P((0.1, 0.3), "head.up"), bl / 2 - hs * P((0.0, 0.12), "head.fwd")
                               if plan == "creature" else P((0.0, 0.05), "head.z")])
            head = kit.put(prim.superellipsoid(1, 1, 1, g["round"], g["round"], RING_M, SEG_L), head_c, (0, 0, 0), (hs * g["h_wide"] / 2, hs / 2, hs / 2), "head",
                           P((0.0, 1.0), "head.jam"))
            vcolor(head, pattern)
            out.append(Part(head, kit.matte("head.mat"), "head"))
            if g["ears_on"] > P((0.45, 0.55), "ears.gate"):
                es = g["ear_size"] * hs * P((1.4, 1.8), "ear.k")
                for sgn in (-1.0, 1.0):
                    e = kit.put(parts.ear(g["ear_type"], es, "ear"), head_c + [sgn * hs * g["h_wide"] * P((0.22, 0.32), "ear.x"), hs * P((0.42, 0.52), "ear.y"), 0.0],
                                (0, 0, -sgn * P((5.0, 25.0), "ear.tilt")), (1, 1, 1), "ear")
                    vcolor(e, lambda pos, nrm: np.tile(c1, (len(pos), 1)))
                    out.append(Part(e, kit.matte("ear.mat"), "ear"))
            if g["horn"] != "none":
                for sgn in (-1.0, 1.0):
                    out.append(parts.horn(g["horn"], head_c + [sgn * hs * P((0.2, 0.3), "horn.x"), hs * P((0.42, 0.5), "horn.y"), 0.0], sgn,
                                          hs * P((0.5, 0.8), "horn.k"), "horn"))
        if plan == "creature":
            out += parts.tail(g["tail_type"], np.array([0.0, lift + bh * P((0.45, 0.6), "tail.rise"), -bl / 2 + P((0.02, 0.06), "tail.in")]),
                              g["tail_len"], g["tail_up"], tuple(c1), tuple(c2), "tail")
        lt = g["leg_thick"]
        for k in range(legs):
            sx = -1.0 if k % 2 == 0 else 1.0
            sz = -1.0 if k < 2 and legs == QUAD else 1.0
            lx, lz = sx * bw * P((0.22, 0.3), "leg.x"), (sz * bl * P((0.2, 0.28), "leg.z") if legs == QUAD else 0.0)
            leg = kit.put(prim.capsule(lt, max(lift - lt, P((0.01, 0.03), "leg.min")), SEG_M, RING_S), (lx, (lift + lt) / 2, lz), (0, 0, 0), (1, 1, 1), "leg")
            vcolor(leg, pattern)
            out.append(Part(leg, kit.matte("leg.mat"), "leg"))
            ft = kit.put(parts.sphere(RING_S, SEG_M), (lx, lt * P((0.5, 0.6), "foot.y"), lz + lt * P((0.2, 0.4), "foot.z")), (0, 0, 0),
                         (lt * P((1.15, 1.4), "foot.w"), lt * P((0.55, 0.7), "foot.h"), lt * P((1.4, 1.8), "foot.l")), "foot")
            out.append(Part(ft.colored(kit.tint(tuple(c2), "foot.c")), kit.matte("foot.mat"), "foot"))
        if plan == "wheeled":
            wr = g["wheel_r"]
            for sx in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    for w_ in parts.wheel(g["wheel_style"], wr, wr * P((0.45, 0.7), "wheel.w"), tuple(c2), "wheel"):
                        w_.mesh = kit.put(w_.mesh, (sx * bw * P((0.42, 0.5), "wheel.x"), wr, sz * bl * P((0.28, 0.36), "wheel.z")), (0, 0, 0), (1, 1, 1), "wheelp", 0.0)
                        out.append(w_)
        if plan == "based":
            base = kit.put(prim.superellipsoid(1, 1, 1, P((0.3, 0.6), "base.e"), P((0.3, 0.6), "base.e2"), RING_S, SEG_M), (0, lift + bh * P((0.02, 0.06), "base.y"), 0),
                           (0, 0, 0), (bw * P((0.6, 0.8), "base.w"), bh * P((0.06, 0.1), "base.h"), bl * P((0.6, 0.8), "base.l")), "base")
            vcolor(base, lambda pos, nrm: np.tile(c2, (len(pos), 1)))
            out.append(Part(base, kit.matte("base.mat"), "base"))
        if g["spikes"] > P((0.5, 0.65), "spike.gate"):
            n = g["spike_n"]
            for i in range(n):
                z = bl * P((0.3, 0.4), "spike.span") * (2.0 * i / max(n - 1, 1) - 1.0)
                sp = kit.put(parts.cone(g["spike_h"] * bh * P((0.12, 0.2), "spike.r"), g["spike_h"] * bh, "spike"), (0, lift + bh * P((0.9, 0.98), "spike.y"), z * P((0.85, 1.0), "spike.z")),
                             (0, 0, 0), (1, 1, 1), "spike")
                vcolor(sp, lambda pos, nrm: np.tile(c2, (len(pos), 1)))
                out.append(Part(sp, kit.matte("spike.mat"), "spike"))
        if cat in ("food", "nature") and plan in ("blob", "based"):
            out += parts.stem(g["stem"], np.array([0.0, lift + bh * P((0.92, 0.99), "stem.y"), 0.0]), bh * P((0.12, 0.22), "stem.len"), bh * P((0.025, 0.04), "stem.th"),
                              tuple(c2 * P((0.5, 0.8), "stem.dk")), "stem")
            out += parts.leaf(g["leaves"], np.array([0.0, lift + bh * P((0.92, 0.99), "leaf.y"), 0.0]), bh * P((0.16, 0.26), "leaf.s"), P((20.0, 60.0), "leaf.tilt"),
                              (P((0.15, 0.35), "lf.r"), P((0.55, 0.8), "lf.g"), P((0.15, 0.35), "lf.b")), "leaf")
        er = (hs if head_c is not None else bh) * P((0.15, 0.19), "eye.k") * g["eye_scale"] * (1.0 if head_c is not None else P((0.9, 1.2), "eye.body"))
        centre = head_c if head_c is not None else np.array([0.0, lift + bh * P((0.55, 0.7), "eye.y"), 0.0])
        rz = (hs if head_c is not None else bl) / 2
        eye_pos = np.array([0.0, centre[1] + (hs * P((0.0, 0.12), "eye.lift") if head_c is not None else 0.0), centre[2] + rz * P((0.82, 0.92), "eye.out")])
        out, ep, er2, eg, s = normalise(out, eye_pos, er, er * P((2.1, 2.5), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "category": cat})


register(GenericToy())
__all__ = ["GenericToy"]
