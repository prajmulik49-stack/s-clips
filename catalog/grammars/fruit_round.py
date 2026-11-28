"""fruit_round: apple, orange, tomato, pear, pumpkin, lemon, onion, egg ... (spec v3 section 3).

Identity (kept): a rounded solid of revolution with a stem or a dimple, in the word's colour family. Free (varied):
height, roundness, belly position, taper, top/bottom dimples, lobes, bumpiness, stem and leaf types, colours,
gradient/pattern, gloss, eye placement.
"""
from __future__ import annotations

import numpy as np

from engine.geom import primitives as P
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, lerp3, normalise, place, register, vcolor
from engine.geom.material import Material
from engine.geom.mesh import merge
from engine.unique.genome import B, C, F, H, Spec

GREEN = [(0.22, 0.40)]
PALETTES: dict[str, dict] = {
    "apple": {"arcs": [(0.96, 1.03, 3), (0.22, 0.34, 2), (0.12, 0.18, 1)], "sat": (0.62, 0.95), "val": (0.72, 1.0)},
    "orange": {"arcs": [(0.05, 0.09)], "sat": (0.78, 1.0), "val": (0.88, 1.0)},
    "lemon": {"arcs": [(0.13, 0.17, 3), (0.20, 0.27, 1)], "sat": (0.7, 1.0), "val": (0.9, 1.0)},
    "tomato": {"arcs": [(0.97, 1.02), (0.12, 0.15, 0.5)], "sat": (0.75, 1.0), "val": (0.78, 1.0)},
    "pear": {"arcs": [(0.2, 0.3, 2), (0.14, 0.19, 1)], "sat": (0.55, 0.9), "val": (0.8, 1.0)},
    "pumpkin": {"arcs": [(0.05, 0.1)], "sat": (0.75, 1.0), "val": (0.85, 1.0)},
    "egg": {"arcs": [(0.08, 0.12)], "sat": (0.0, 0.25), "val": (0.9, 1.0)},
    "onion": {"arcs": [(0.0, 0.1, 1), (0.78, 0.9, 1)], "sat": (0.2, 0.6), "val": (0.8, 1.0)},
    "default": {"arcs": [(0.0, 1.0)], "sat": (0.6, 0.95), "val": (0.8, 1.0)},
}
# word -> shape restrictions (identity)
SHAPES: dict[str, dict] = {
    "apple": {"h": (0.82, 1.1), "taper": (0.0, 0.3), "belly": (0.46, 0.62), "round": (0.6, 0.85), "dtop": (0.08, 0.2),
              "dbot": (0.02, 0.1), "lobes": [0, 0, 5], "lobe_amp": (0.0, 0.05), "stem": ["stick", "curved", "twig", "knob"]},
    "orange": {"h": (0.88, 1.05), "taper": (-0.05, 0.1), "round": (0.7, 0.95), "belly": (0.45, 0.55), "dtop": (0.0, 0.06),
               "stem": ["none", "knob", "stick"], "pattern": ["solid", "speckle", "blush"], "lobes": [0, 0, 0, 4, 5]},
    "lemon": {"h": (0.85, 1.0), "taper": (-0.1, 0.1), "round": (0.6, 0.9), "belly": (0.45, 0.55), "dtop": (0.0, 0.05),
              "stem": ["none", "knob"], "pattern": ["solid", "speckle", "blush"]},
    "tomato": {"h": (0.72, 0.95), "taper": (-0.1, 0.1), "round": (0.6, 0.9), "belly": (0.45, 0.58), "dtop": (0.05, 0.2), "lobes": [0, 0, 3, 4, 5],
               "stem": ["twig", "knob", "stick"]},
    "pear": {"h": (1.15, 1.45), "taper": (0.28, 0.55), "belly": (0.3, 0.45), "stem": ["stick", "curved", "twig"]},
    "pumpkin": {"h": (0.7, 0.95), "lobes": [4, 5, 5], "lobe_amp": (0.05, 0.12), "stem": ["stick", "knob", "curved"],
                "pattern": ["solid", "stripes", "blush"]},
    "egg": {"h": (1.15, 1.4), "taper": (0.1, 0.3), "stem": ["none"], "leaf": ["none"], "dtop": (0.0, 0.0)},
}


class FruitRound(Grammar):
    name = "fruit_round"
    spec = Spec([
        F("h", 0.75, 1.45), F("round", 0.55, 1.25), F("belly", 0.32, 0.7), F("taper", -0.2, 0.55),
        F("dtop", 0.0, 0.22), F("dbot", 0.0, 0.12), C("lobes", [0, 0, 0, 3, 4, 5], w=0.8), F("lobe_amp", 0.0, 0.12, w=0.6),
        F("bump_amp", 0.0, 0.035, w=0.6), F("bump_freq", 3.0, 9.0, w=0.4),
        C("stem", ["none", "stick", "curved", "twig", "knob"]), F("stem_len", 0.1, 0.3, w=0.6), F("stem_thick", 0.025, 0.05, w=0.4),
        C("stem_col", ["brown", "green", "dark"], w=0.7),
        C("leaf", ["none", "one", "two", "three"]), F("leaf_size", 0.2, 0.45, w=0.6), F("leaf_tilt", 20.0, 70.0, w=0.4),
        H("leaf_hue", GREEN, w=0.7),
        H("hue1"), H("hue2"), F("sat", 0.0, 1.0, w=0.5), F("val", 0.0, 1.0, w=0.5), F("grad", 0.0, 1.0, w=0.9),
        C("grad_dir", ["up", "down"], w=0.6),
        C("pattern", ["solid", "blush", "speckle", "stripes", "dots"]), F("pat_scale", 3.0, 9.0, w=0.5), B("pat_flip", 0.3),
        F("gloss", 0.25, 0.95, w=0.7), F("shin", 20.0, 110.0, w=0.5),
        F("eye_scale", 0.85, 1.3, w=0.5), F("eye_y", 0.42, 0.62, w=0.5), F("pupil_x", -0.7, 0.7, w=0.2), F("pupil_y", -0.6, 0.5, w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        pal = PALETTES.get(word, PALETTES["default"])
        r: dict = {"hue1": pal["arcs"], "hue2": pal["arcs"], "sat": (0.0, 1.0), "val": (0.0, 1.0)}
        for k, v in SHAPES.get(word, {}).items():
            r[k] = v
        return r

    def build(self, g: dict, word: str) -> Built:
        pal = PALETTES.get(word, PALETTES["default"])
        S, K = 72, 44
        H_ = g["h"]
        t = np.linspace(0, 1, K + 2)[1:-1]
        gam = np.log(0.5) / np.log(g["belly"])
        base = np.sin(np.pi * np.clip(t ** gam, 0, 1)) ** g["round"]
        width = np.clip(1.0 - g["taper"] * (t - 0.5) * 1.6, 0.35, 1.8)
        r0 = 0.5 * base * width
        phi = np.linspace(0, 2 * np.pi, S, endpoint=False)
        rings = []
        for k, tt in enumerate(t):
            r = r0[k] * (1.0 + (g["lobe_amp"] * np.cos(int(g["lobes"]) * phi) * np.sin(np.pi * tt) ** 0.6
                                if int(g["lobes"]) else 0.0))
            y = H_ * tt
            if tt > 0.5:
                y = y - g["dtop"] * H_ * np.exp(-(r / 0.2) ** 2)
            else:
                y = y + g["dbot"] * H_ * np.exp(-(r / 0.2) ** 2)
            rings.append(np.stack([r * np.cos(phi), np.broadcast_to(y, phi.shape), r * np.sin(phi)], 1))
        y_top = H_ - g["dtop"] * H_
        y_bot = g["dbot"] * H_
        body = P.rings_to_mesh([np.array([0.0, y_bot, 0.0]), *rings, np.array([0.0, y_top, 0.0])])
        if g["bump_amp"] > 1e-4:
            body = P.noise_displace(body, g["bump_freq"], g["bump_amp"], seed=int(g["hue1"] * 1000) % 997)
        c1 = hsv(g["hue1"], spread_unit(pal["sat"], g["sat"]), spread_unit(pal["val"], g["val"]))
        c2 = hsv(g["hue2"], spread_unit(pal["sat"], 1 - g["sat"] * 0.5), spread_unit(pal["val"], g["val"]))
        c2 = lerp3(c2, (1, 1, 1), 0.15)
        up = 1.0 if g["grad_dir"] == "up" else -1.0
        pat = g["pattern"]
        ps = g["pat_scale"]

        def colour(pos, nrm):
            u = np.clip(pos[:, 1] / max(H_, 1e-6), 0, 1)
            gm = np.clip((u if up > 0 else 1 - u), 0, 1)
            gm = gm * gm * (3 - 2 * gm) * g["grad"]
            rgb = np.array(c1)[None, :] * (1 - gm[:, None]) + np.array(c2)[None, :] * gm[:, None]
            ang = np.arctan2(pos[:, 2], pos[:, 0])
            if pat == "blush":
                d = np.clip(nrm[:, 0] * 0.6 + nrm[:, 2] * 0.5 + 0.3, 0, 1) ** 2 * 0.65
                rgb = rgb * (1 - d[:, None]) + np.array(c2)[None, :] * d[:, None]
            elif pat == "stripes":
                s = 0.5 + 0.5 * np.cos(ang * int(round(ps)) * (1 if not g["pat_flip"] else 2))
                rgb = rgb * (1 - 0.55 * (s > 0.62)[:, None]) + np.array(c2)[None, :] * 0.55 * (s > 0.62)[:, None]
            elif pat == "speckle":
                h = hash3(pos * ps * 6.0, 3)
                m = (h > 0.955)[:, None]
                rgb = np.where(m, np.array(c2)[None, :] * 0.8 + 0.1, rgb)
            elif pat == "dots":
                q = pos * ps * 1.6
                cell = np.floor(q)
                loc = q - cell - 0.5
                hh = hash3(cell, 5)
                m = ((hh > 0.55) & (np.linalg.norm(loc, axis=1) < 0.26))[:, None]
                rgb = np.where(m, np.array(c2)[None, :], rgb)
            return rgb

        vcolor(body, colour)
        parts = [Part(body, Material(spec=g["gloss"], shin=g["shin"], rim=0.18), "body")]
        stem_rgb = {"brown": (0.45, 0.28, 0.14), "green": (0.30, 0.55, 0.16), "dark": (0.25, 0.17, 0.10)}[g["stem_col"]]
        top = np.array([0.0, y_top, 0.0])
        sl, st = g["stem_len"], g["stem_thick"]
        if g["stem"] == "stick":
            path = np.array([top + [0, -0.05, 0], top + [0.0, sl * 0.5, 0.0], top + [0.0, sl, 0.0]])
            parts.append(Part(P.tube(path, lambda u: st * (1.0 - 0.25 * u), 10).colored(stem_rgb), Material(spec=0.2), "stem"))
        elif g["stem"] == "curved":
            path = np.array([top + [0, -0.05, 0], top + [0.0, sl * 0.55, 0.0], top + [sl * 0.4, sl * 0.95, 0.0],
                             top + [sl * 0.8, sl * 1.0, 0.0]])
            parts.append(Part(P.tube(path, lambda u: st * (1.0 - 0.3 * u), 10).colored(stem_rgb), Material(spec=0.2), "stem"))
        elif g["stem"] == "twig":
            path = np.array([top + [0, -0.05, 0], top + [0.01, sl * 0.6, 0.0], top + [0.04, sl * 1.1, 0.0]])
            parts.append(Part(P.tube(path, lambda u: st * (1.0 - 0.55 * u), 10).colored(stem_rgb), Material(spec=0.2), "stem"))
        elif g["stem"] == "knob":
            parts.append(Part(place(P.sphere(1.0, 10, 16), top + [0, sl * 0.35, 0], scl=(st * 2.1, st * 1.4, st * 2.1))
                              .colored(stem_rgb), Material(spec=0.3), "stem"))
        nleaf = {"none": 0, "one": 1, "two": 2, "three": 3}[g["leaf"]]
        leaf_rgb = hsv(g["leaf_hue"], 0.75, 0.62)
        for i in range(nleaf):
            ang = (i / max(nleaf, 1)) * 360.0 + 20.0
            ls = g["leaf_size"]
            leaf = P.superellipsoid(ls / 2, 0.012, ls * 0.27, 1.0, 1.0, 9, 20)
            leaf = place(leaf, top + [0, min(sl * 0.4, 0.1), 0], (0, ang, g["leaf_tilt"]))
            leaf = place(leaf, (0, 0, 0))
            parts.append(Part(leaf.colored(leaf_rgb), Material(spec=0.35, shin=40), "leaf"))
        # eyes: on the front surface at eye_y of the height
        ti = int(np.clip(g["eye_y"] * (K - 1), 0, K - 1))
        rr = float(r0[ti] * (1.0 + (g["lobe_amp"] * np.cos(int(g["lobes"]) * np.pi / 2) if int(g["lobes"]) else 0.0)))
        eye_r = 0.115 * g["eye_scale"] * max(0.6, min(1.3, rr * 2.0))
        ey = float(rings[ti][0, 1])
        eye_pos = np.array([0.0, ey, rr * 0.93 + eye_r * 0.25])
        parts, ep, er, eg, s = normalise(parts, eye_pos, eye_r, eye_r * 2.25)
        return Built(parts, ep, er, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word})


def spread_unit(rng: tuple[float, float], u: float) -> float:
    return rng[0] + (rng[1] - rng[0]) * float(np.clip(u, 0, 1))


register(FruitRound())
__all__ = ["FruitRound", "merge"]
