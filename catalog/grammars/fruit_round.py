"""fruit_round: apple, orange, tomato, pear, pumpkin, lemon, onion, egg, banana ... (spec v3 section 3).

Identity (kept): a rounded solid of revolution with a stem or a dimple, in the word's colour family (apple red/green/yellow,
banana yellow/green, ...). Free: macro (which stem / leaf recipe, which pattern), meso (height, roundness, belly, taper, dimples,
lobes, bend, recipe strength, colours, gloss, eye placement) and micro (noise seed and amplitude, per-part jitter, colour shifts).
Every number is a ``P(...)``: meso ones are declared in ``SPEC`` (selected by maximin), micro ones are drawn per build.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, RING_FRUIT, SEG_FRUIT, TAU
from engine.core.params import P
from engine.creative import kit, parts
from engine.creative.recipe import shape_with_recipe
from engine.geom import ops
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, lerp3, normalise, register, vcolor
from engine.unique.genome import Spec

LEAF_HUES = P.hue([(0.22, 0.40)], "leaf_hue", w=0.7)
EMPTY: list = []

# word colour families: hue arcs (weighted), saturation range, value range - all P descriptors (used as genome restrictions)
PALETTES: dict[str, dict] = {
    "apple": {"hue": P.hue([(0.96, 1.03, 3), (0.22, 0.34, 2), (0.12, 0.18, 1)], "h"), "sat": P((0.62, 0.95), "s"), "val": P((0.72, 1.0), "v")},
    "orange": {"hue": P.hue([(0.05, 0.09)], "h"), "sat": P((0.78, 1.0), "s"), "val": P((0.88, 1.0), "v")},
    "lemon": {"hue": P.hue([(0.13, 0.17, 3), (0.20, 0.27, 1)], "h"), "sat": P((0.7, 1.0), "s"), "val": P((0.9, 1.0), "v")},
    "tomato": {"hue": P.hue([(0.97, 1.02), (0.12, 0.15, 0.5)], "h"), "sat": P((0.75, 1.0), "s"), "val": P((0.78, 1.0), "v")},
    "pear": {"hue": P.hue([(0.2, 0.3, 2), (0.14, 0.19, 1)], "h"), "sat": P((0.55, 0.9), "s"), "val": P((0.8, 1.0), "v")},
    "pumpkin": {"hue": P.hue([(0.05, 0.1)], "h"), "sat": P((0.75, 1.0), "s"), "val": P((0.85, 1.0), "v")},
    "egg": {"hue": P.hue([(0.08, 0.12)], "h"), "sat": P((0.0, 0.25), "s"), "val": P((0.9, 1.0), "v")},
    "onion": {"hue": P.hue([(0.0, 0.1, 1), (0.78, 0.9, 1)], "h"), "sat": P((0.2, 0.6), "s"), "val": P((0.8, 1.0), "v")},
    "banana": {"hue": P.hue([(0.14, 0.17, 4), (0.2, 0.26, 1)], "h"), "sat": P((0.75, 1.0), "s"), "val": P((0.85, 1.0), "v")},
    "default": {"hue": P.hue([(0.0, 1.0)], "h"), "sat": P((0.6, 0.95), "s"), "val": P((0.8, 1.0), "v")},
}
# word identity: ranges / allowed choices (P descriptors or lists)
SHAPES: dict[str, dict] = {
    "apple": {"h": P((0.82, 1.1), "h"), "taper": P((0.0, 0.3), "t"), "belly": P((0.46, 0.62), "b"), "round": P((0.6, 0.85), "r"),
              "dtop": P((0.08, 0.2), "dt"), "dbot": P((0.02, 0.1), "db"), "lobes": P([0, 0, 5], "l"), "lobe_amp": P((0.0, 0.05), "la"),
              "stem": ["stick", "curved", "twig", "knob"], "bend": P((-6.0, 6.0), "bd")},
    "orange": {"h": P((0.88, 1.05), "h"), "taper": P((-0.05, 0.1), "t"), "round": P((0.7, 0.95), "r"), "belly": P((0.45, 0.55), "b"),
               "dtop": P((0.0, 0.06), "dt"), "stem": ["none", "knob", "stick"], "pattern": ["solid", "speckle", "blush"],
               "lobes": P([0, 0, 0, 4, 5], "l")},
    "lemon": {"h": P((0.85, 1.0), "h"), "taper": P((-0.1, 0.1), "t"), "round": P((0.6, 0.9), "r"), "belly": P((0.45, 0.55), "b"),
              "dtop": P((0.0, 0.05), "dt"), "stem": ["none", "knob"], "pattern": ["solid", "speckle", "blush"]},
    "tomato": {"h": P((0.72, 0.95), "h"), "taper": P((-0.1, 0.1), "t"), "round": P((0.6, 0.9), "r"), "belly": P((0.45, 0.58), "b"),
               "dtop": P((0.05, 0.2), "dt"), "lobes": P([0, 0, 3, 4, 5], "l"), "stem": ["twig", "knob", "stick"]},
    "pear": {"h": P((1.15, 1.45), "h"), "taper": P((0.28, 0.55), "t"), "belly": P((0.3, 0.45), "b"), "stem": ["stick", "curved", "twig"]},
    "pumpkin": {"h": P((0.7, 0.95), "h"), "lobes": P([4, 5, 5], "l"), "lobe_amp": P((0.05, 0.12), "la"), "stem": ["stick", "knob", "curved"],
                "pattern": ["solid", "stripes", "blush"]},
    "egg": {"h": P((1.15, 1.4), "h"), "taper": P((0.1, 0.3), "t"), "stem": ["none"], "leaf": ["none"], "dtop": P((0.0, 0.0), "dt")},
    "banana": {"h": P((2.4, 3.3), "h"), "taper": P((-0.1, 0.1), "t"), "round": P((0.45, 0.7), "r"), "belly": P((0.42, 0.58), "b"),
               "dtop": P((0.0, 0.0), "dt"), "dbot": P((0.0, 0.0), "db"), "lobes": P([0], "l"), "bend": P((62.0, 105.0), "bd"),
               "stem": ["stick", "knob"], "leaf": ["none"], "pattern": ["solid", "speckle", "stripes"], "recipe_strength": P((0.0, 0.35), "rs")},
}


def span(rng: P, u: float) -> float:
    return rng.lo + (rng.hi - rng.lo) * float(np.clip(u, 0, 1))


class FruitRound(Grammar):
    name = "fruit_round"
    required_parts = ("body",)
    spec = Spec([
        P((0.75, 1.45), "h"), P((0.55, 1.25), "round"), P((0.32, 0.7), "belly"), P((-0.2, 0.55), "taper"), P((0.0, 0.22), "dtop"),
        P((0.0, 0.12), "dbot"), P([0, 0, 0, 3, 4, 5], "lobes", w=0.8), P((0.0, 0.12), "lobe_amp", w=0.6), P((-12.0, 12.0), "bend", w=0.7),
        P((0.0, 1.0), "recipe_strength", w=0.7), P((0.0, 0.035), "bump_amp", w=0.6), P((3.0, 9.0), "bump_freq", w=0.4),
        P(["none", "stick", "curved", "twig", "knob"], "stem"), P((0.1, 0.3), "stem_len", w=0.6), P((0.025, 0.05), "stem_thick", w=0.4),
        P(["brown", "green", "dark"], "stem_col", w=0.7), P(["none", "one", "two", "three"], "leaf"), P((0.2, 0.45), "leaf_size", w=0.6),
        P((20.0, 70.0), "leaf_tilt", w=0.4), LEAF_HUES,
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P((0.0, 1.0), "sat", w=0.5), P((0.0, 1.0), "val", w=0.5),
        P((0.0, 1.0), "grad", w=0.9), P(["up", "down"], "grad_dir", w=0.6), P(["solid", "blush", "speckle", "stripes", "dots"], "pattern"),
        P((3.0, 9.0), "pat_scale", w=0.5), P.flag("pat_flip", w=0.3), P((0.25, 0.95), "gloss", w=0.7), P((20.0, 110.0), "shin", w=0.5),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.42, 0.62), "eye_y", w=0.5), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        pal = PALETTES.get(word, PALETTES["default"])
        r: dict = {"hue1": pal["hue"], "hue2": pal["hue"]}
        r.update(SHAPES.get(word, {}))
        return r

    def _build(self, g: dict, word: str) -> Built:
        pal = PALETTES.get(word, PALETTES["default"])
        S, K = SEG_FRUIT, RING_FRUIT
        H_ = g["h"]
        t = np.linspace(0, 1, K + 2)[1:-1]
        gam = np.log(0.5) / np.log(g["belly"])
        base = np.sin(np.pi * np.clip(t ** gam, 0, 1)) ** g["round"]
        width = np.clip(1.0 - g["taper"] * (t - 0.5) * P((1.4, 1.8), "taper_k"), P((0.3, 0.4), "wmin"), P((1.6, 2.0), "wmax"))
        r0 = 0.5 * base * width
        phi = np.linspace(0, TAU, S, endpoint=False)
        lobes = int(g["lobes"])
        lobe_phase = P((0.0, TAU), "lobe.phase")
        dimple_w = P((0.16, 0.24), "dimple.w")
        rings = []
        for k, tt in enumerate(t):
            r = r0[k] * (1.0 + (g["lobe_amp"] * np.cos(lobes * phi + lobe_phase) * np.sin(np.pi * tt) ** 0.5 if lobes else 0.0))
            y = H_ * tt
            if tt > 0.5:
                y = y - g["dtop"] * H_ * np.exp(-((r / dimple_w) ** 2))
            else:
                y = y + g["dbot"] * H_ * np.exp(-((r / dimple_w) ** 2))
            rings.append(np.stack([r * np.cos(phi), np.broadcast_to(y, phi.shape), r * np.sin(phi)], 1))
        y_top, y_bot = H_ - g["dtop"] * H_, g["dbot"] * H_
        body = prim.rings_to_mesh([np.array([0.0, y_bot, 0.0]), *rings, np.array([0.0, y_top, 0.0])])
        if abs(g["bend"]) > 0.0:
            body = ops.bend(body, 1, g["bend"], P([0, 2], "bend.side"))
        body, recipe = shape_with_recipe(body, ["bend", "taper", "inflate", "squash", "twist"], "body.recipe",
                                         g["recipe_strength"] * P((0.15, 0.5), "recipe.scale"), [1])
        amp = g["bump_amp"] * P((0.7, 1.3), "bump.k")
        if amp > 0.0:
            body = prim.noise_displace(body, g["bump_freq"] * P((0.8, 1.25), "bump.f"), amp, P((1, 999983), "bump.seed", integer=True))
        c1 = tint(hsv(g["hue1"], span(pal["sat"], g["sat"]), span(pal["val"], g["val"])), "c1")
        c2 = lerp3(tint(hsv(g["hue2"], span(pal["sat"], 1 - g["sat"] * 0.5), span(pal["val"], g["val"])), "c2"), (1, 1, 1), P((0.08, 0.24), "c2.lift"))
        up = 1.0 if g["grad_dir"] == "up" else -1.0
        pat, ps = g["pattern"], g["pat_scale"]
        blush_k, stripe_cut = P((0.5, 0.8), "blush.k"), P((0.55, 0.7), "stripe.cut")
        speckle_cut, dots_cut, dots_r = P((0.94, 0.975), "speckle.cut"), P((0.45, 0.65), "dots.cut"), P((0.2, 0.32), "dots.r")
        stripe_dark, speckle_mix = P((0.4, 0.65), "stripe.dark"), P((0.7, 0.9), "speckle.mix")
        speckle_scale, speckle_lift, dots_scale = P((5.0, 7.0), "speckle.scale"), P((0.06, 0.14), "speckle.lift"), P((1.3, 1.9), "dots.scale")
        blush_dir = np.array([P((0.4, 0.8), "blush.dx"), 0.0, P((0.35, 0.7), "blush.dz")])
        blush_off = P((0.2, 0.4), "blush.off")
        seed_a, seed_b = P((1, 9999), "pat.seed1", integer=True), P((1, 9999), "pat.seed2", integer=True)
        H_safe = max(H_, EPS)
        cc1, cc2 = np.array(c1), np.array(c2)

        def colour(pos, nrm):
            u = np.clip(pos[:, 1] / H_safe, 0, 1)
            gm = np.clip(u if up > 0 else 1 - u, 0, 1)
            gm = gm * gm * (3 - 2 * gm) * g["grad"]
            rgb = cc1[None, :] * (1 - gm[:, None]) + cc2[None, :] * gm[:, None]
            ang = np.arctan2(pos[:, 2], pos[:, 0])
            if pat == "blush":
                d = np.clip(nrm @ blush_dir + blush_off, 0, 1) ** 2 * blush_k
                rgb = rgb * (1 - d[:, None]) + cc2[None, :] * d[:, None]
            elif pat == "stripes":
                sv = 0.5 + 0.5 * np.cos(ang * int(round(ps)) * (2 if g["pat_flip"] else 1))
                m = (sv > stripe_cut)[:, None]
                rgb = rgb * (1 - stripe_dark * m) + cc2[None, :] * stripe_dark * m
            elif pat == "speckle":
                m = (hash3(pos * ps * speckle_scale, seed_a) > speckle_cut)[:, None]
                rgb = np.where(m, cc2[None, :] * speckle_mix + speckle_lift, rgb)
            elif pat == "dots":
                q = pos * ps * dots_scale
                cell = np.floor(q)
                loc = q - cell - 0.5
                m = ((hash3(cell, seed_b) > dots_cut) & (np.linalg.norm(loc, axis=1) < dots_r))[:, None]
                rgb = np.where(m, cc2[None, :], rgb)
            return rgb

        vcolor(body, colour)
        out = [Part(body, kit.glossy("body.mat") if g["gloss"] > 0.5 else kit.matte("body.mat"), "body")]
        stem_rgb = {"brown": (P((0.4, 0.5), "sr"), P((0.24, 0.32), "sg"), P((0.1, 0.18), "sb")),
                    "green": (P((0.26, 0.36), "sr"), P((0.5, 0.6), "sg"), P((0.12, 0.2), "sb")),
                    "dark": (P((0.2, 0.3), "sr"), P((0.13, 0.2), "sg"), P((0.07, 0.13), "sb"))}[g["stem_col"]]
        top = np.array([0.0, y_top, 0.0])
        out += parts.stem(g["stem"], top, g["stem_len"] * P((0.9, 1.1), "stem.len"), g["stem_thick"] * P((0.9, 1.1), "stem.thick"), stem_rgb, "stem")
        nleaf = {"none": 0, "one": 1, "two": 2, "three": 3}[g["leaf"]]
        out += parts.leaf(nleaf, top + [0, min(g["stem_len"] * P((0.3, 0.5), "leaf.low"), P((0.06, 0.12), "leaf.cap")), 0], g["leaf_size"], g["leaf_tilt"],
                          hsv(g["leaf_hue"], P((0.65, 0.85), "leaf.s"), P((0.5, 0.72), "leaf.v")), "leaf")
        ti = int(np.clip(g["eye_y"] * (K - 1), 0, K - 1))
        rr = float(r0[ti] * (1.0 + (g["lobe_amp"] * np.cos(lobes * np.pi / 2 + lobe_phase) if lobes else 0.0)))
        eye_r = P((0.1, 0.13), "eye.base") * g["eye_scale"] * max(P((0.55, 0.65), "eye.lo"), min(P((1.2, 1.4), "eye.hi"), rr * 2.0))
        ey = float(rings[ti][0, 1])
        eye_pos = np.array([0.0, ey, rr * P((0.9, 0.96), "eye.z") + eye_r * P((0.2, 0.3), "eye.out")])
        out, ep, er, eg, s = normalise(out, eye_pos, eye_r, eye_r * P((2.1, 2.45), "eye.gapk"))
        return Built(out, ep, er, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "recipe": [r[0] for r in recipe]})


def tint(rgb, key: str):
    return kit.tint(rgb, key)


register(FruitRound())
__all__ = ["FruitRound", "PALETTES", "SHAPES", "EMPTY", "Part"]
