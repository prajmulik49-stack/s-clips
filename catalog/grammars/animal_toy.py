"""animal_toy: cat, dog, pig, cow, horse, lion, bear, rabbit, elephant, monkey, tiger, zebra ... (spec v3 section 3).

Identity (kept per species): ear family, tail family, snout length, trunk / horns / mane, body ratio.
Free (varied): proportions, ear size/tilt, tail length, leg length, patterns (spots, stripes, patches, belly, socks,
gradient), colours (natural or toy), eye placement and size.
"""
from __future__ import annotations

import numpy as np

from engine.geom import primitives as P
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, normalise, place, register, vcolor
from engine.geom.material import Material
from engine.geom.mesh import Mesh, merge
from engine.unique.genome import C, F, H, Spec

EARS = ["pointy", "tall_pointy", "round", "small_round", "big_round", "long", "floppy"]
TAILS = ["stub", "long", "curly", "bushy", "pom", "thin_tuft"]
ALL = {"ear_type": EARS, "tail_type": TAILS}

# species -> identity restrictions (ranges / allowed choices) and natural colour families (hue arcs, weighted)
SPECIES: dict[str, dict] = {
    "cat": {"ear_type": ["pointy", "tall_pointy"], "tail_type": ["long", "curly", "bushy", "thin_tuft"],
            "snout_len": (0.0, 0.05), "horn": ["none"], "mane": ["none"], "trunk": ["none"], "h_wide": (1.05, 1.3),
            "h_size": (0.7, 0.95), "h_round": (0.85, 1.0), "leg_len": (0.1, 0.28), "b_len": (0.8, 1.1),
            "leg_thick": (0.09, 0.13), "ear_size": (0.3, 0.5), "arcs": [(0.05, 0.10, 3), (0.0, 1.0, 1)]},
    "dog": {"ear_type": ["floppy", "pointy", "round"], "tail_type": ["long", "curly", "bushy", "stub"],
            "snout_len": (0.25, 0.5), "horn": ["none"], "mane": ["none"], "trunk": ["none"], "h_wide": (0.9, 1.1),
            "arcs": [(0.06, 0.11, 3), (0.0, 1.0, 1)]},
    "bear": {"ear_type": ["small_round", "round"], "tail_type": ["stub", "pom"], "snout_len": (0.12, 0.3),
             "horn": ["none"], "mane": ["none"], "trunk": ["none"], "b_h": (0.75, 0.95), "h_wide": (1.05, 1.25),
             "leg_thick": (0.12, 0.17), "arcs": [(0.05, 0.1, 3), (0.0, 1.0, 1)]},
    "rabbit": {"ear_type": ["long"], "tail_type": ["pom"], "snout_len": (0.0, 0.12), "horn": ["none"],
               "mane": ["none"], "trunk": ["none"], "ear_size": (0.4, 0.6), "arcs": [(0.0, 1.0, 1), (0.08, 0.12, 2)]},
    "pig": {"ear_type": ["floppy", "pointy"], "tail_type": ["curly"], "snout_len": (0.18, 0.32), "horn": ["none"],
            "mane": ["none"], "trunk": ["none"], "b_len": (0.95, 1.3), "leg_len": (0.12, 0.25),
            "arcs": [(0.96, 1.02, 3), (0.0, 1.0, 1)]},
    "cow": {"ear_type": ["round", "floppy"], "tail_type": ["thin_tuft"], "snout_len": (0.2, 0.35),
            "horn": ["short", "curved", "none"], "mane": ["none"], "trunk": ["none"], "pattern": ["patches", "spots", "solid"],
            "b_len": (1.0, 1.4), "arcs": [(0.0, 1.0, 1)]},
    "horse": {"ear_type": ["pointy", "tall_pointy"], "tail_type": ["long", "bushy"], "snout_len": (0.4, 0.6),
              "horn": ["none"], "mane": ["ring", "none"], "trunk": ["none"], "leg_len": (0.38, 0.55),
              "b_len": (1.05, 1.4), "neck": (0.12, 0.25), "arcs": [(0.05, 0.1, 3), (0.0, 1.0, 1)]},
    "lion": {"ear_type": ["small_round", "round"], "tail_type": ["thin_tuft"], "snout_len": (0.1, 0.25),
             "horn": ["none"], "mane": ["fluffy", "ring"], "trunk": ["none"], "arcs": [(0.09, 0.13, 3), (0.0, 1.0, 1)]},
    "elephant": {"ear_type": ["big_round", "floppy"], "tail_type": ["thin_tuft", "stub"], "snout_len": (0.0, 0.1),
                 "horn": ["none"], "mane": ["none"], "trunk": ["short", "long"], "ear_size": (0.4, 0.6),
                 "leg_thick": (0.14, 0.2), "b_h": (0.85, 1.0), "arcs": [(0.58, 0.64, 3), (0.0, 1.0, 1)]},
    "monkey": {"ear_type": ["round", "big_round"], "tail_type": ["long", "curly"], "snout_len": (0.05, 0.18),
               "horn": ["none"], "mane": ["none"], "trunk": ["none"], "arcs": [(0.06, 0.1, 3), (0.0, 1.0, 1)]},
    "tiger": {"ear_type": ["small_round", "round"], "tail_type": ["long"], "snout_len": (0.12, 0.25),
              "horn": ["none"], "mane": ["none"], "trunk": ["none"], "pattern": ["stripes"],
              "arcs": [(0.07, 0.1, 3), (0.0, 1.0, 1)]},
    "zebra": {"ear_type": ["pointy", "tall_pointy"], "tail_type": ["thin_tuft"], "snout_len": (0.3, 0.5),
              "horn": ["none"], "mane": ["ring"], "trunk": ["none"], "pattern": ["stripes"], "leg_len": (0.3, 0.5),
              "sat1": (0.0, 0.15), "val1": (0.9, 1.0), "arcs": [(0.0, 1.0, 1)]},
}


def cone(radius: float, height: float, seg: int = 16) -> Mesh:
    return P.lathe(np.array([[0.0, 0.0], [radius, 1e-4], [radius * 0.62, height * 0.5], [0.0, height]]), seg, cap_ends=False)


def ear_mesh(kind: str, size: float) -> Mesh:
    """Ear template with its base at the origin, pointing +y, thin in z."""
    if kind == "pointy":
        return place(cone(size * 0.5, size), scl=(1.0, 1.0, 0.45))
    if kind == "tall_pointy":
        return place(cone(size * 0.42, size * 1.5), scl=(1.0, 1.0, 0.4))
    if kind in ("round", "small_round", "big_round"):
        k = {"round": 0.5, "small_round": 0.36, "big_round": 0.78}[kind]
        return place(P.sphere(1.0, 12, 20), (0, size * k * 0.8, 0), scl=(size * k, size * k, size * 0.18))
    if kind == "long":
        return place(P.capsule(size * 0.17, size * 1.3, 14, 6), (0, size * 0.85, 0), scl=(1.0, 1.0, 0.55))
    return place(P.sphere(1.0, 12, 20), (0, size * 0.3, 0), scl=(size * 0.34, size * 0.62, size * 0.13))   # floppy


class AnimalToy(Grammar):
    name = "animal_toy"
    spec = Spec([
        C("species", list(SPECIES), w=0.0001),
        F("b_len", 0.8, 1.4), F("b_h", 0.55, 0.95), F("b_w", 0.55, 0.9), F("b_round", 0.55, 1.0, w=0.6),
        F("h_size", 0.55, 0.95), F("h_wide", 0.9, 1.25, w=0.6), F("h_round", 0.7, 1.0, w=0.5), F("neck", 0.0, 0.25, w=0.6),
        F("snout_len", 0.0, 0.6), F("snout_w", 0.3, 0.6, w=0.5),
        C("ear_type", EARS), F("ear_size", 0.15, 0.5), F("ear_spread", 0.4, 0.75, w=0.6), F("ear_tilt", -20.0, 30.0, w=0.5),
        C("tail_type", TAILS), F("tail_len", 0.3, 1.0, w=0.8), F("tail_up", -0.3, 0.8, w=0.6),
        F("leg_len", 0.12, 0.55), F("leg_thick", 0.08, 0.2, w=0.7), C("foot", ["round", "boot", "paw"], w=0.6),
        C("horn", ["none", "short", "long", "curved"]), F("horn_size", 0.15, 0.4, w=0.5),
        C("mane", ["none", "ring", "fluffy"]), F("mane_size", 0.2, 0.45, w=0.5),
        C("trunk", ["none", "short", "long"]),
        C("pattern", ["solid", "spots", "stripes", "patches", "belly", "socks", "gradient"]), F("pat_scale", 3.0, 9.0, w=0.6),
        F("pat_amount", 0.3, 0.9, w=0.5),
        H("hue1"), F("sat1", 0.0, 0.95, w=0.7), F("val1", 0.25, 1.0, w=0.7), H("hue2"), F("sat2", 0.0, 0.95, w=0.5),
        F("val2", 0.2, 1.0, w=0.5), F("belly", 0.0, 1.0, w=0.5),
        F("eye_scale", 0.85, 1.3, w=0.6), F("eye_gap", 0.8, 1.3, w=0.5), F("eye_y", 0.1, 0.5, w=0.4),
        F("pupil_x", -0.7, 0.7, w=0.2), F("pupil_y", -0.6, 0.5, w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        sp = SPECIES.get(word, SPECIES["cat"])
        r = {k: v for k, v in sp.items() if k != "arcs"}
        r["species"] = [word if word in SPECIES else "cat"]
        r["hue1"] = sp["arcs"]
        r["hue2"] = [(0.0, 1.0)]
        if "pattern" not in r:
            r["pattern"] = ["solid", "spots", "stripes", "patches", "belly", "socks", "gradient"]
        for k in ("sat1", "val1"):
            if k in sp:
                r[k] = sp[k]
        return r

    def build(self, g: dict, word: str) -> Built:
        fur = hsv(g["hue1"], g["sat1"], g["val1"])
        fur2 = hsv(g["hue2"], g["sat2"], g["val2"])
        belly_c = tuple(min(1.0, c * 0.4 + 0.62) for c in fur)
        leg_len = g["leg_len"]
        bh, bw, bl = g["b_h"], g["b_w"], g["b_len"]
        body_c = np.array([0.0, leg_len + bh * 0.5, 0.0])
        body = place(P.superellipsoid(1, 1, 1, g["b_round"], g["b_round"], 22, 36), body_c, scl=(bw / 2, bh / 2, bl / 2))
        hs = g["h_size"] * bh
        hy = leg_len + bh * 0.62 + g["neck"] * bh
        hz = bl / 2 - hs * 0.05
        head_c = np.array([0.0, hy, hz])
        ha, hb, hc = hs * g["h_wide"] / 2, hs / 2, hs / 2
        head = place(P.superellipsoid(1, 1, 1, g["h_round"], g["h_round"], 20, 32), head_c, scl=(ha, hb, hc))
        parts: list[Part] = []
        matte = Material(spec=0.18, shin=18, rim=0.2)

        def pattern(meshpos, nrm):
            n = len(meshpos)
            rgb = np.tile(np.array(fur), (n, 1))
            amt, sc, pat = g["pat_amount"], g["pat_scale"], g["pattern"]
            if pat == "belly" or g["belly"] > 0.55:
                m = np.clip(-nrm[:, 1] * 2.0 - 0.1, 0, 1) * min(1.0, g["belly"] + 0.3)
                rgb = rgb * (1 - m[:, None]) + np.array(belly_c) * m[:, None]
            if pat == "spots":
                q = meshpos * sc * 0.9
                cell = np.floor(q)
                loc = q - cell - 0.5
                m = ((hash3(cell, 7) > 1 - 0.55 * amt) & (np.linalg.norm(loc, axis=1) < 0.32))[:, None]
                rgb = np.where(m, np.array(fur2), rgb)
            elif pat == "stripes":
                s = 0.5 + 0.5 * np.sin(meshpos[:, 2] * sc * 2.2 + 1.7 * np.sin(meshpos[:, 1] * 3.0))
                m = (s > 1.0 - 0.45 * amt)[:, None]
                rgb = np.where(m, np.array(fur2), rgb)
            elif pat == "patches":
                from engine.geom.primitives import value_noise3
                m = (value_noise3(meshpos * sc * 0.45, 11) > 0.55 - 0.4 * amt)[:, None]
                rgb = np.where(m, np.array(fur2), rgb)
            elif pat == "socks":
                m = (meshpos[:, 1] < leg_len * 0.45)[:, None]
                rgb = np.where(m, np.array(fur2), rgb)
            elif pat == "gradient":
                u = np.clip(meshpos[:, 1] / max(leg_len + bh + hs, 1e-6), 0, 1)[:, None]
                rgb = rgb * (1 - u * amt) + np.array(fur2) * (u * amt)
            return rgb

        vcolor(body, pattern)
        vcolor(head, pattern)
        parts += [Part(body, matte, "body"), Part(head, matte, "head")]
        # snout + nose
        sl = g["snout_len"]
        if sl > 0.03:
            sn = place(P.superellipsoid(1, 1, 1, 0.9, 0.9, 14, 24), head_c + [0, -hb * 0.28, hc * 0.9 + sl * hs * 0.22],
                       scl=(g["snout_w"] * ha, hb * 0.5, sl * hs * 0.5 + 0.02))
            vcolor(sn, lambda pos, nrm: np.tile(np.array(belly_c if g["belly"] > 0.4 else fur), (len(pos), 1)))
            parts.append(Part(sn, matte, "snout"))
            nose_c = head_c + [0, -hb * 0.2, hc * 0.9 + sl * hs * 0.5 + 0.03]
        else:
            nose_c = head_c + [0, -hb * 0.25, hc * 0.97]
        nose = place(P.sphere(1.0, 8, 14), nose_c, scl=(hs * 0.09, hs * 0.07, hs * 0.07))
        parts.append(Part(nose.colored((0.15, 0.1, 0.12) if g["val1"] > 0.45 else (0.9, 0.55, 0.6)), Material(spec=0.6, shin=60), "nose"))
        # ears
        es = g["ear_size"] * hs * 1.6
        for sgn in (-1.0, 1.0):
            ear = ear_mesh(g["ear_type"], es)
            floppy = g["ear_type"] == "floppy"
            tilt = sgn * -(g["ear_tilt"] + (115 if floppy else 0))
            at = head_c + [sgn * ha * g["ear_spread"], hb * (0.55 if not floppy else 0.4), -hc * 0.1]
            ear = place(ear, at, (0, 0, tilt))
            vcolor(ear, lambda pos, nrm: np.tile(np.array(fur), (len(pos), 1)))
            parts.append(Part(ear, matte, "ear"))
            if g["ear_type"] in ("pointy", "tall_pointy", "round", "big_round", "long"):
                inner = place(ear_mesh(g["ear_type"], es * 0.62), at + [0, es * 0.06, hc * 0.1], (0, 0, tilt), scl=(0.8, 0.8, 0.8))
                parts.append(Part(inner.colored(belly_c if g["val1"] < 0.8 else (0.95, 0.65, 0.7)), matte, "ear_in"))
        # tail
        t0 = np.array([0.0, leg_len + bh * 0.55, -bl / 2 + 0.03])
        tl, tu, tt = g["tail_len"], g["tail_up"], g["tail_type"]
        tcol = np.array(fur)
        if tt == "long":
            path = np.array([t0, t0 + [0, tu * tl * 0.3, -tl * 0.35], t0 + [0, tu * tl * 0.75, -tl * 0.6], t0 + [0, tu * tl * 1.1 + 0.1, -tl * 0.7]])
            parts.append(Part(P.tube(path, lambda u: 0.055 * (1 - 0.3 * u), 10).colored(tcol), matte, "tail"))
        elif tt == "thin_tuft":
            path = np.array([t0, t0 + [0, -0.05, -tl * 0.4], t0 + [0, -0.18 * tl, -tl * 0.6]])
            parts.append(Part(P.tube(path, 0.03, 8).colored(tcol), matte, "tail"))
            parts.append(Part(place(P.sphere(1.0, 8, 12), path[-1] + [0, -0.03, -0.03], scl=(0.07, 0.1, 0.07)).colored(fur2), matte, "tuft"))
        elif tt == "curly":
            u = np.linspace(0, 1, 28)
            path = np.stack([0.07 * np.sin(u * 9) * u, 0.06 * (1 - np.cos(u * 9)) * u + u * tu * tl * 0.3, -u * tl * 0.55], 1) + t0
            parts.append(Part(P.tube(path, 0.04, 8).colored(tcol), matte, "tail"))
        elif tt == "bushy":
            parts.append(Part(place(P.sphere(1.0, 12, 20), t0 + [0, tu * 0.25 * tl, -tl * 0.34],
                                    (-12 * tu, 0, 0), (0.12 + 0.06 * tl, 0.14 + 0.07 * tl, 0.3 * tl + 0.1)).colored(tcol), matte, "tail"))
        elif tt == "pom":
            parts.append(Part(place(P.sphere(1.0, 10, 16), t0 + [0, 0.02, -0.05], scl=(0.1, 0.1, 0.1)).colored(belly_c), matte, "tail"))
        else:
            parts.append(Part(place(P.sphere(1.0, 10, 16), t0 + [0, 0, -0.03], scl=(0.06, 0.06, 0.08)).colored(tcol), matte, "tail"))
        # legs
        lt = g["leg_thick"]
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                lx, lz = sx * bw * 0.28, sz * bl * 0.27
                leg = place(P.capsule(lt, max(leg_len - lt, 0.02), 12, 5), (lx, (leg_len + lt) / 2, lz))
                vcolor(leg, lambda pos, nrm: pattern(pos, nrm))
                parts.append(Part(leg, matte, "leg"))
                if g["foot"] in ("boot", "paw"):
                    foot = place(P.sphere(1.0, 10, 14), (lx, lt * 0.55, lz + lt * 0.3), scl=(lt * 1.25, lt * 0.62, lt * 1.6))
                    parts.append(Part(foot.colored(fur2 if g["foot"] == "boot" else fur), matte, "foot"))
        # horns
        if g["horn"] != "none":
            hz2 = g["horn_size"] * hs * 1.6
            for sgn in (-1.0, 1.0):
                at = head_c + [sgn * ha * 0.5, hb * 0.78, hc * 0.05]
                if g["horn"] == "curved":
                    u = np.linspace(0, 1, 14)
                    path = np.stack([sgn * 0.12 * hz2 * np.sin(u * 2.4), hz2 * u * 0.9, 0.0 * u], 1) + at
                    horn = P.tube(path, lambda uu: 0.045 * (1 - 0.9 * uu) + 0.004, 8)
                else:
                    horn = place(cone(0.05 + hz2 * 0.12, hz2 * (1.5 if g["horn"] == "long" else 0.8)), at, (0, 0, -sgn * 14))
                parts.append(Part(horn.colored((0.96, 0.93, 0.82)), Material(spec=0.5, shin=50), "horn"))
        # mane
        if g["mane"] != "none":
            ms = g["mane_size"] * 1.6 * hs
            if g["mane"] == "ring":
                mane = place(P.sphere(1.0, 14, 24), head_c + [0, hb * 0.1, -hc * 0.55], scl=(ha * 1.05 + ms * 0.4, hb + ms * 0.45, hc * 0.55))
                parts.append(Part(mane.colored(fur2), matte, "mane"))
            else:
                n = 10
                for i in range(n):
                    a = 2 * np.pi * i / n
                    puff = place(P.sphere(1.0, 8, 12), head_c + [np.cos(a) * (ha + ms * 0.2), np.sin(a) * (hb + ms * 0.2), -hc * 0.45],
                                 scl=(ms * 0.5, ms * 0.5, ms * 0.4))
                    parts.append(Part(puff.colored(fur2), matte, "mane"))
        # trunk
        if g["trunk"] != "none":
            tl2 = 0.6 if g["trunk"] == "long" else 0.35
            u = np.linspace(0, 1, 16)
            path = np.stack([0 * u, head_c[1] - hb * 0.15 - u * tl2 * 0.9 + 0.0, head_c[2] + hc * 0.8 + 0.25 * np.sin(u * 2.6) * tl2], 1)
            tr = P.tube(path, lambda uu: hs * 0.16 * (1 - 0.55 * uu) + 0.01, 14)
            vcolor(tr, lambda pos, nrm: np.tile(np.array(fur), (len(pos), 1)))
            parts.append(Part(tr, matte, "trunk"))
        # eyes on the head front
        er = hs * 0.17 * g["eye_scale"]
        ey = head_c[1] + hb * (0.2 + g["eye_y"] * 0.6)
        ez = head_c[2] + hc * float(np.sqrt(max(1 - ((ey - head_c[1]) / hb) ** 2 - (er * 1.2 / ha) ** 2, 0.2)))
        eye_pos = np.array([0.0, ey, ez - er * 0.15])
        parts, ep, er2, eg, s = normalise(parts, eye_pos, er, er * 2.3 * g["eye_gap"])
        return Built(parts, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word})


register(AnimalToy())
__all__ = ["AnimalToy", "SPECIES", "merge"]
