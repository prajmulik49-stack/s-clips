"""animal_toy: cat, dog, pig, cow, horse, lion, bear, rabbit, elephant, monkey, tiger, zebra ... (spec v3 section 3).

Identity (kept per species): ear family, tail family, snout length, trunk / horns / mane, body ratio.
Macro: which ear / tail / horn / mane / pattern recipe. Meso: proportions, ear size and tilt, tail length, leg length, colours,
eye placement (genome, selected by maximin). Micro: operator recipes on body and head, per-part jitter, noise, colour shifts.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, RING_L, RING_M, RING_S, SEG_L, SEG_M
from engine.core.params import P
from engine.creative import kit, parts
from engine.creative.recipe import shape_with_recipe
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, normalise, register, vcolor
from engine.unique.genome import Spec

EARS = ["pointy", "tall_pointy", "round", "small_round", "big_round", "long", "floppy"]
TAILS = ["stub", "long", "curly", "bushy", "pom", "thin_tuft"]
PATTERNS = ["solid", "spots", "stripes", "patches", "belly", "socks", "gradient"]
ANY_HUE = P.hue([(0.0, 1.0, 1)], "h")


# species -> identity restrictions; values are P descriptors (ranges, choices, hue arcs) or plain lists of names
SPECIES: dict[str, dict] = {
    "cat": {"ear_type": ["pointy", "tall_pointy"], "tail_type": ["long", "curly", "bushy", "thin_tuft"], "snout_len": P((0.0, 0.05), "x"),
            "horn": ["none"], "mane": ["none"], "trunk": ["none"], "h_wide": P((1.05, 1.3), "x"), "h_size": P((0.7, 0.95), "x"),
            "h_round": P((0.85, 1.0), "x"), "leg_len": P((0.1, 0.28), "x"), "b_len": P((0.8, 1.1), "x"), "leg_thick": P((0.09, 0.13), "x"),
            "ear_size": P((0.3, 0.5), "x"), "hue1": P.hue([(0.05, 0.10, 3), (0.0, 1.0, 1)], "h")},
    "dog": {"ear_type": ["floppy", "pointy", "round"], "tail_type": ["long", "curly", "bushy", "stub"], "snout_len": P((0.25, 0.5), "x"),
            "horn": ["none"], "mane": ["none"], "trunk": ["none"], "h_wide": P((0.9, 1.1), "x"), "hue1": P.hue([(0.06, 0.11, 3), (0.0, 1.0, 1)], "h")},
    "bear": {"ear_type": ["small_round", "round"], "tail_type": ["stub", "pom"], "snout_len": P((0.12, 0.3), "x"), "horn": ["none"],
             "mane": ["none"], "trunk": ["none"], "b_h": P((0.75, 0.95), "x"), "h_wide": P((1.05, 1.25), "x"), "leg_thick": P((0.12, 0.17), "x"),
             "hue1": P.hue([(0.05, 0.10, 3), (0.0, 1.0, 1)], "h")},
    "rabbit": {"ear_type": ["long"], "tail_type": ["pom"], "snout_len": P((0.0, 0.12), "x"), "horn": ["none"], "mane": ["none"],
               "trunk": ["none"], "ear_size": P((0.4, 0.6), "x"), "hue1": P.hue([(0.08, 0.12, 2), (0.0, 1.0, 1)], "h")},
    "pig": {"ear_type": ["floppy", "pointy"], "tail_type": ["curly"], "snout_len": P((0.18, 0.32), "x"), "horn": ["none"], "mane": ["none"],
            "trunk": ["none"], "b_len": P((0.95, 1.3), "x"), "leg_len": P((0.12, 0.25), "x"), "hue1": P.hue([(0.96, 1.02, 3), (0.0, 1.0, 1)], "h")},
    "cow": {"ear_type": ["round", "floppy"], "tail_type": ["thin_tuft"], "snout_len": P((0.2, 0.35), "x"), "horn": ["short", "curved", "none"],
            "mane": ["none"], "trunk": ["none"], "pattern": ["patches", "spots", "solid"], "b_len": P((1.0, 1.4), "x"), "hue1": ANY_HUE},
    "horse": {"ear_type": ["pointy", "tall_pointy"], "tail_type": ["long", "bushy"], "snout_len": P((0.5, 0.7), "x"), "horn": ["none"],
              "mane": ["ring"], "trunk": ["none"], "leg_len": P((0.5, 0.65), "x"), "leg_thick": P((0.06, 0.09), "x"), "b_len": P((1.05, 1.35), "x"),
              "b_h": P((0.55, 0.72), "x"), "b_w": P((0.45, 0.6), "x"), "h_size": P((0.5, 0.68), "x"), "h_wide": P((0.75, 0.95), "x"), "neck": P((0.22, 0.32), "x"),
              "hue1": P.hue([(0.05, 0.10, 3), (0.0, 1.0, 1)], "h"), "pattern": ["solid", "socks", "gradient"]},
    "lion": {"ear_type": ["small_round", "round"], "tail_type": ["thin_tuft"], "snout_len": P((0.1, 0.25), "x"), "horn": ["none"],
             "mane": ["fluffy", "ring"], "trunk": ["none"], "hue1": P.hue([(0.09, 0.13, 3), (0.0, 1.0, 1)], "h")},
    "elephant": {"ear_type": ["big_round", "floppy"], "tail_type": ["thin_tuft", "stub"], "snout_len": P((0.0, 0.1), "x"), "horn": ["none"],
                 "mane": ["none"], "trunk": ["short", "long"], "ear_size": P((0.4, 0.6), "x"), "leg_thick": P((0.14, 0.2), "x"),
                 "b_h": P((0.85, 1.0), "x"), "hue1": P.hue([(0.58, 0.64, 3), (0.0, 1.0, 1)], "h")},
    "unicorn": {"ear_type": ["pointy", "tall_pointy"], "tail_type": ["bushy", "long"], "snout_len": P((0.4, 0.6), "x"), "horn": ["none"], "mane": ["fluffy", "ring"], "trunk": ["none"],
                "leg_len": P((0.38, 0.55), "x"), "b_len": P((1.05, 1.4), "x"), "neck": P((0.12, 0.25), "x"), "pattern": ["solid", "gradient"], "sat1": P((0.0, 0.3), "x"),
                "val1": P((0.88, 1.0), "x"), "hue1": ANY_HUE, "sat2": P((0.35, 0.8), "x"), "val2": P((0.8, 1.0), "x")},
    "yak": {"ear_type": ["round", "small_round"], "tail_type": ["thin_tuft"], "snout_len": P((0.15, 0.3), "x"), "horn": ["curved"], "mane": ["none"], "trunk": ["none"],
            "b_h": P((0.8, 1.0), "x"), "b_len": P((1.0, 1.3), "x"), "leg_len": P((0.1, 0.22), "x"), "pattern": ["solid", "patches"],
            "hue1": P.hue([(0.05, 0.1, 3), (0.0, 1.0, 1)], "h"), "sat1": P((0.2, 0.6), "x"), "val1": P((0.15, 0.45), "x")},
    "monkey": {"ear_type": ["round", "big_round"], "tail_type": ["long", "curly"], "snout_len": P((0.05, 0.18), "x"), "horn": ["none"],
               "mane": ["none"], "trunk": ["none"], "hue1": P.hue([(0.06, 0.10, 3), (0.0, 1.0, 1)], "h")},
    "tiger": {"ear_type": ["small_round", "round"], "tail_type": ["long"], "snout_len": P((0.12, 0.25), "x"), "horn": ["none"],
              "mane": ["none"], "trunk": ["none"], "pattern": ["stripes"], "hue1": P.hue([(0.07, 0.10, 3), (0.0, 1.0, 1)], "h")},
    "zebra": {"ear_type": ["pointy", "tall_pointy"], "tail_type": ["thin_tuft"], "snout_len": P((0.3, 0.5), "x"), "horn": ["none"],
              "mane": ["ring"], "trunk": ["none"], "pattern": ["stripes"], "leg_len": P((0.3, 0.5), "x"), "sat1": P((0.0, 0.15), "x"),
              "val1": P((0.9, 1.0), "x"), "hue1": ANY_HUE},
}


class AnimalToy(Grammar):
    name = "animal_toy"
    required_parts = ("body", "head")
    spec = Spec([
        P(list(SPECIES), "species", w=0.0001),
        P((0.8, 1.4), "b_len"), P((0.55, 0.95), "b_h"), P((0.55, 0.9), "b_w"), P((0.55, 1.0), "b_round", w=0.6),
        P((0.55, 0.95), "h_size"), P((0.9, 1.25), "h_wide", w=0.6), P((0.7, 1.0), "h_round", w=0.5), P((0.0, 0.25), "neck", w=0.6),
        P((0.0, 0.6), "snout_len"), P((0.3, 0.6), "snout_w", w=0.5),
        P(EARS, "ear_type"), P((0.15, 0.5), "ear_size"), P((0.4, 0.75), "ear_spread", w=0.6), P((-20.0, 30.0), "ear_tilt", w=0.5),
        P(TAILS, "tail_type"), P((0.3, 1.0), "tail_len", w=0.8), P((-0.3, 0.8), "tail_up", w=0.6),
        P((0.12, 0.55), "leg_len"), P((0.08, 0.2), "leg_thick", w=0.7), P(["round", "boot", "paw"], "foot", w=0.6),
        P(["none", "short", "long", "curved"], "horn"), P((0.15, 0.4), "horn_size", w=0.5),
        P(["none", "ring", "fluffy"], "mane"), P((0.2, 0.45), "mane_size", w=0.5), P(["none", "short", "long"], "trunk"),
        P(PATTERNS, "pattern"), P((3.0, 9.0), "pat_scale", w=0.6), P((0.3, 0.9), "pat_amount", w=0.5),
        P.hue([(0.0, 1.0)], "hue1"), P((0.0, 0.95), "sat1", w=0.7), P((0.25, 1.0), "val1", w=0.7), P.hue([(0.0, 1.0)], "hue2"),
        P((0.0, 0.95), "sat2", w=0.5), P((0.2, 1.0), "val2", w=0.5), P((0.0, 1.0), "belly", w=0.5), P((0.0, 1.0), "recipe_strength", w=0.6),
        P((0.85, 1.3), "eye_scale", w=0.6), P((0.8, 1.3), "eye_gap", w=0.5), P((0.1, 0.5), "eye_y", w=0.4),
        P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        sp = SPECIES.get(word, SPECIES["cat"])
        r = dict(sp)
        r["species"] = [word if word in SPECIES else "cat"]
        r.setdefault("pattern", PATTERNS)
        return r

    def _build(self, g: dict, word: str) -> Built:
        fur = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "fur")
        fur2 = kit.tint(hsv(g["hue2"], g["sat2"], g["val2"]), "fur2")
        lift = P((0.55, 0.7), "belly.lift")
        belly_c = tuple(min(1.0, c * P((0.3, 0.5), "belly.mix") + lift) for c in fur)
        leg_len, bh, bw, bl = g["leg_len"], g["b_h"], g["b_w"], g["b_len"]
        body_c = np.array([0.0, leg_len + bh * 0.5, 0.0])
        body = prim.superellipsoid(1, 1, 1, g["b_round"], g["b_round"], RING_L, SEG_L)
        body, _rb = shape_with_recipe(body, ["bend", "taper", "inflate", "squash"], "body.recipe", g["recipe_strength"] * P((0.1, 0.35), "recipe.k"), [2])
        body = kit.put(body, body_c, (0, 0, 0), (bw / 2, bh / 2, bl / 2), "body", P((0.0, 1.0), "body.jam"))
        hs = g["h_size"] * bh
        hy = leg_len + bh * P((0.58, 0.66), "head.rise") + g["neck"] * bh
        hz = bl / 2 - hs * P((0.02, 0.09), "head.fwd")
        head_c = np.array([0.0, hy, hz])
        ha, hb, hc = hs * g["h_wide"] / 2, hs / 2, hs / 2
        head = prim.superellipsoid(1, 1, 1, g["h_round"], g["h_round"], RING_M, SEG_L)
        head, _rh = shape_with_recipe(head, ["bend", "taper", "inflate", "squash"], "head.recipe", g["recipe_strength"] * P((0.1, 0.3), "recipe.hk"), [1])
        head = kit.put(head, head_c, (0, 0, 0), (ha, hb, hc), "head", P((0.0, 1.0), "head.jam"))
        pat, amt, sc = g["pattern"], g["pat_amount"], g["pat_scale"]
        belly_gate = P((0.45, 0.65), "belly.gate")
        spot_cut, spot_r, stripe_f, stripe_w = P((0.5, 0.62), "spot.cut"), P((0.28, 0.36), "spot.r"), P((1.8, 2.6), "stripe.f"), P((0.35, 0.55), "stripe.w")
        patch_f, patch_cut = P((0.38, 0.52), "patch.f"), P((0.45, 0.65), "patch.cut")
        sock_h, wob = P((0.38, 0.5), "sock.h"), P((2.4, 3.6), "stripe.wob")
        spot_scale, belly_k = P((0.8, 1.0), "spot.scale"), P((0.2, 0.4), "belly.k")
        belly_off = P((0.06, 0.14), "belly.off")
        seeds = [P((1, 9999), f"pat.seed{i}", integer=True) for i in range(3)]
        fur_a, fur2_a, belly_a = np.array(fur), np.array(fur2), np.array(belly_c)
        total_h = max(leg_len + bh + hs, EPS)

        def pattern(pos, nrm):
            n = len(pos)
            rgb = np.tile(fur_a, (n, 1))
            if pat == "belly" or g["belly"] > belly_gate:
                m = np.clip(-nrm[:, 1] * 2.0 - belly_off, 0, 1) * min(1.0, g["belly"] + belly_k)
                rgb = rgb * (1 - m[:, None]) + belly_a * m[:, None]
            if pat == "spots":
                q = pos * sc * spot_scale
                cell = np.floor(q)
                loc = q - cell - 0.5
                m = ((hash3(cell, seeds[0]) > 1 - spot_cut * amt) & (np.linalg.norm(loc, axis=1) < spot_r))[:, None]
                rgb = np.where(m, fur2_a, rgb)
            elif pat == "stripes":
                sv = 0.5 + 0.5 * np.sin(pos[:, 2] * sc * stripe_f + wob * np.sin(pos[:, 1] * 3.0 + seeds[1] * stripe_f))
                rgb = np.where((sv > 1.0 - stripe_w * amt)[:, None], fur2_a, rgb)
            elif pat == "patches":
                m = (prim.value_noise3(pos * sc * patch_f, seeds[2]) > patch_cut - amt * stripe_w)[:, None]
                rgb = np.where(m, fur2_a, rgb)
            elif pat == "socks":
                rgb = np.where((pos[:, 1] < leg_len * sock_h)[:, None], fur2_a, rgb)
            elif pat == "gradient":
                u = np.clip(pos[:, 1] / total_h, 0, 1)[:, None]
                rgb = rgb * (1 - u * amt) + fur2_a * (u * amt)
            return rgb

        vcolor(body, pattern)
        vcolor(head, pattern)
        out: list[Part] = [Part(body, kit.matte("body.mat"), "body"), Part(head, kit.matte("head.mat"), "head")]
        # snout + nose
        sl = g["snout_len"]
        if sl > P((0.02, 0.04), "snout.gate"):
            sn = prim.superellipsoid(1, 1, 1, P((0.8, 1.0), "snout.e"), P((0.8, 1.0), "snout.e2"), RING_S, SEG_M)
            sn = kit.put(sn, head_c + [0, -hb * P((0.22, 0.34), "snout.drop"), hc * P((0.85, 0.95), "snout.z") + sl * hs * P((0.18, 0.26), "snout.out")], (0, 0, 0),
                         (g["snout_w"] * ha, hb * P((0.42, 0.58), "snout.h"), sl * hs * 0.5 + P((0.01, 0.03), "snout.min")), "snout")
            vcolor(sn, lambda pos, nrm: np.tile(belly_a if g["belly"] > belly_gate - belly_off else fur_a, (len(pos), 1)))
            out.append(Part(sn, kit.matte("snout.mat"), "snout"))
            nose_c = head_c + [0, -hb * P((0.15, 0.25), "nose.drop"), hc * P((0.85, 0.95), "nose.z") + sl * hs * 0.5 + P((0.02, 0.04), "nose.out")]
        else:
            nose_c = head_c + [0, -hb * P((0.2, 0.3), "nose.drop"), hc * P((0.94, 1.0), "nose.z")]
        nose = kit.put(parts.sphere(RING_S, SEG_M), nose_c, (0, 0, 0), (hs * P((0.07, 0.11), "nose.w"), hs * P((0.05, 0.09), "nose.h"), hs * P((0.05, 0.09), "nose.d")), "nose", 0.0)
        dark = g["val1"] > P((0.4, 0.5), "nose.gate")
        nose_rgb = (P((0.1, 0.2), "n1"), P((0.07, 0.13), "n2"), P((0.09, 0.15), "n3")) if dark else (P((0.85, 0.95), "n4"), P((0.5, 0.6), "n5"), P((0.55, 0.65), "n6"))
        out.append(Part(nose.colored(kit.tint(nose_rgb, "nose.c")), kit.glossy("nose.mat"), "nose"))
        # ears
        es = g["ear_size"] * hs * P((1.45, 1.75), "ear.k")
        ear_pink_gate = P((0.75, 0.85), "ei.gate")
        for sgn in (-1.0, 1.0):
            e = parts.ear(g["ear_type"], es, "ear")
            floppy = g["ear_type"] == "floppy"
            tilt = sgn * -(g["ear_tilt"] + (P((100.0, 125.0), "ear.droop") if floppy else 0.0) + P((-4.0, 4.0), "ear.asym"))
            at = head_c + [sgn * ha * g["ear_spread"], hb * (P((0.5, 0.6), "ear.rise") if not floppy else P((0.35, 0.45), "ear.rise2")), -hc * P((0.05, 0.16), "ear.back")]
            e = kit.put(e, at, (0, 0, tilt), (1, 1, 1), "ear")
            vcolor(e, lambda pos, nrm: np.tile(fur_a, (len(pos), 1)))
            out.append(Part(e, kit.matte("ear.mat"), "ear"))
            if g["ear_type"] in ("pointy", "tall_pointy", "round", "big_round", "long"):
                inner = parts.ear(g["ear_type"], es * P((0.55, 0.7), "ear.inner"), "earin")
                s_in = P((0.75, 0.85), "ei.s")
                inner = kit.put(inner, at + [0, es * P((0.04, 0.08), "ei.up"), hc * P((0.08, 0.12), "ei.out")], (0, 0, tilt), (s_in, s_in, s_in), "earin")
                pink = belly_c if g["val1"] < ear_pink_gate else (P((0.92, 0.98), "ei1"), P((0.6, 0.7), "ei2"), P((0.64, 0.74), "ei3"))
                out.append(Part(inner.colored(kit.tint(pink, "ei.c")), kit.matte("ear.in.mat"), "ear_in"))
        # tail
        root = np.array([0.0, leg_len + bh * P((0.5, 0.6), "tail.rise"), -bl / 2 + P((0.02, 0.05), "tail.in")])
        out += parts.tail(g["tail_type"], root, g["tail_len"], g["tail_up"], fur, fur2, "tail")
        # legs
        lt = g["leg_thick"]
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                lx, lz = sx * bw * P((0.24, 0.32), "leg.x"), sz * bl * P((0.23, 0.31), "leg.z")
                leg = prim.capsule(lt, max(leg_len - lt, P((0.01, 0.03), "leg.min")), SEG_M, RING_S)
                leg = kit.put(leg, (lx, (leg_len + lt) / 2, lz), (0, 0, 0), (1, 1, 1), "leg")
                vcolor(leg, pattern)
                out.append(Part(leg, kit.matte("leg.mat"), "leg"))
                if g["foot"] in ("boot", "paw"):
                    ft = kit.put(parts.sphere(RING_S, SEG_M), (lx, lt * P((0.5, 0.6), "foot.y"), lz + lt * P((0.25, 0.4), "foot.z")), (0, 0, 0),
                                 (lt * P((1.15, 1.4), "foot.w"), lt * P((0.55, 0.7), "foot.h"), lt * P((1.4, 1.8), "foot.l")), "foot")
                    out.append(Part(ft.colored(kit.tint(fur2 if g["foot"] == "boot" else fur, "foot.c")), kit.matte("foot.mat"), "foot"))
        # horns, mane, trunk
        if g["horn"] != "none":
            hz2 = g["horn_size"] * hs * P((1.45, 1.75), "horn.k")
            for sgn in (-1.0, 1.0):
                out.append(parts.horn(g["horn"], head_c + [sgn * ha * P((0.45, 0.55), "horn.x"), hb * P((0.72, 0.84), "horn.y"), hc * P((0.0, 0.1), "horn.z")], sgn, hz2, "horn"))
        if g["mane"] != "none":
            out += parts.mane(g["mane"], head_c, ha, hb, hc, g["mane_size"] * hs * P((1.45, 1.75), "mane.k"), fur2, "mane")
        if g["trunk"] != "none":
            out.append(parts.trunk(g["trunk"], head_c, hb, hc, hs, fur, "trunk"))
        if word == "unicorn":                                # one spiral horn on the forehead
            hl_ = hs * P((0.6, 0.85), "uni.l")
            horn = kit.put(parts.cone(hs * P((0.07, 0.1), "uni.r"), hl_, "unihorn"), head_c + [0, hb * P((0.82, 0.92), "uni.y"), hc * P((0.35, 0.5), "uni.z")], (P((10.0, 25.0), "uni.lean"), 0, 0), (1, 1, 1), "unihorn.put", 0.0)
            gold, pearl = np.array(kit.tint(hsv(P((0.1, 0.15), "uni.h"), P((0.4, 0.8), "uni.s"), P((0.9, 1.0), "uni.v")), "unic")), np.array((P((0.93, 1.0), "uni.p"),) * 3)
            band = P((5.0, 9.0), "uni.band")
            vcolor(horn, lambda pos, nrm: np.where((np.sin((pos[:, 1] - head_c[1]) * band / max(hl_, EPS) * 2.0 + np.arctan2(pos[:, 0], pos[:, 2]) * 2.0) > 0)[:, None], gold, pearl))
            out.append(Part(horn, kit.glossy("uni.mat"), "horn"))
        if word == "yak":                                    # long shaggy skirt hanging from the belly
            n_sk = P((6, 10), "yak.n", integer=True)
            for i in range(n_sk):
                side = -1.0 if i % 2 == 0 else 1.0
                z = bl * (-P((0.352, 0.448), "k218c27") + P((0.704, 0.896), "k218c33") * (i // 2) / max(n_sk // 2 - 1, 1))
                sk = kit.put(parts.sphere(RING_S, SEG_M), (side * bw * P((0.38, 0.48), "yak.x"), leg_len + bh * P((0.0, 0.2), "yak.y"), z), (0, 0, side * P((5.0, 15.0), "yak.t")),
                             (bw * P((0.08, 0.13), "yak.w"), bh * P((0.28, 0.4), "yak.h"), bl * P((0.07, 0.11), "yak.d")), "yakskirt", 0.0)
                out.append(Part(sk.colored(kit.tint(tuple(P((0.7, 0.9), "yak.dk") * x for x in fur), "yak.c")), kit.matte("yak.mat"), "fringe"))
        # eyes on the head front
        er = hs * P((0.15, 0.19), "eye.k") * g["eye_scale"]
        ey = head_c[1] + hb * (P((0.15, 0.25), "eye.low") + g["eye_y"] * P((0.5, 0.7), "eye.span"))
        ez = head_c[2] + hc * float(np.sqrt(max(1 - ((ey - head_c[1]) / hb) ** 2 - (er * P((1.1, 1.3), "eye.w") / ha) ** 2, P((0.15, 0.25), "eye.floor"))))
        eye_pos = np.array([0.0, ey, ez - er * P((0.1, 0.2), "eye.sink")])
        out, ep, er2, eg, s = normalise(out, eye_pos, er, er * P((2.1, 2.5), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word})


register(AnimalToy())
__all__ = ["AnimalToy", "SPECIES"]
