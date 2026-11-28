"""vehicle: car, bus, truck, van, jeep ... (spec v3 section 3).

Identity (kept per kind): a bus is long with a full-length cabin, many windows and four or six wheels; a car has a short cabin on
a longer chassis, a truck a cab plus a cargo box, a jeep is boxy and tall. Macro: wheel / window / roof recipes. Meso: proportions,
roundness, wheel size, window count, colours (genome). Micro: recipes on chassis and cabin, per-part jitter, colour shifts.
Orientation: length along z, front at +z (the eyes sit on the windshield and look at the camera in a 3/4 view).
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, FOUR_WHEELS, HALF_TURN, RING_XS, SEG_S
from engine.core.params import P
from engine.creative import kit, parts
from engine.creative.recipe import shape_with_recipe
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hsv, lerp3, normalise, register
from engine.unique.genome import Spec

KINDS: dict[str, dict] = {
    "car": {"len": P((1.4, 1.9), "x"), "ch_h": P((0.28, 0.4), "x"), "width": P((0.62, 0.8), "x"), "cab_len": P((0.42, 0.6), "x"),
            "cab_h": P((0.24, 0.36), "x"), "cab_pos": P((-0.18, 0.02), "x"), "cargo": [False], "win_n": P([2, 3, 4], "x"), "wheel_n": P([4], "x")},
    "bus": {"len": P((2.1, 2.7), "x"), "ch_h": P((0.42, 0.55), "x"), "width": P((0.7, 0.88), "x"), "cab_len": P((0.88, 0.98), "x"),
            "cab_h": P((0.3, 0.42), "x"), "cab_pos": P((-0.02, 0.02), "x"), "cargo": [False], "win_n": P([5, 6, 7, 8], "x"),
            "wheel_n": P([4, 4, 6], "x"), "win_style": ["square", "arch", "strip"]},
    "truck": {"len": P((1.7, 2.3), "x"), "ch_h": P((0.3, 0.42), "x"), "width": P((0.7, 0.86), "x"), "cab_len": P((0.25, 0.34), "x"),
              "cab_h": P((0.3, 0.42), "x"), "cab_pos": P((0.3, 0.4), "x"), "cargo": [True], "win_n": P([1, 2], "x"), "wheel_n": P([4, 6], "x")},
    "van": {"len": P((1.5, 1.9), "x"), "ch_h": P((0.38, 0.5), "x"), "width": P((0.7, 0.85), "x"), "cab_len": P((0.7, 0.9), "x"),
            "cab_h": P((0.28, 0.4), "x"), "cab_pos": P((-0.05, 0.05), "x"), "cargo": [False], "win_n": P([2, 3, 4], "x"), "wheel_n": P([4], "x")},
    "jeep": {"len": P((1.3, 1.7), "x"), "ch_h": P((0.3, 0.42), "x"), "width": P((0.7, 0.85), "x"), "cab_len": P((0.5, 0.7), "x"),
             "cab_h": P((0.3, 0.42), "x"), "cab_pos": P((-0.1, 0.05), "x"), "cargo": [False], "win_n": P([2, 3], "x"), "wheel_n": P([4], "x"),
             "wheel_r": P((0.19, 0.27), "x")},
}


class Vehicle(Grammar):
    name = "vehicle"
    required_parts = ("chassis", "cabin", "tyre")
    spec = Spec([
        P(list(KINDS), "kind", w=0.0001),
        P((1.2, 2.8), "len"), P((0.26, 0.56), "ch_h"), P((0.6, 0.9), "width", w=0.6), P((0.12, 0.7), "round"),
        P((0.25, 0.98), "cab_len"), P((0.22, 0.44), "cab_h"), P((-0.2, 0.42), "cab_pos", w=0.7), P((0.2, 0.9), "cab_round", w=0.6),
        P.flag("cargo", w=0.5), P((0.13, 0.28), "wheel_r"), P((0.08, 0.16), "wheel_w", w=0.5), P([4, 6], "wheel_n", w=0.6),
        P(["plain", "rim", "hub", "star"], "wheel_style"), P(["round", "square", "strip", "arch"], "win_style"),
        P([1, 2, 3, 4, 5, 6, 7, 8], "win_n"), P(["round", "square", "none"], "lights", w=0.7), P(["none", "front", "both"], "bumper", w=0.6),
        P(["none", "side", "roof", "double"], "stripe"), P(["none", "rack", "siren", "sign", "antenna"], "roof"),
        P.hue([(0.0, 1.0)], "hue1"), P((0.55, 1.0), "sat", w=0.5), P((0.7, 1.0), "val", w=0.5), P.hue([(0.0, 1.0)], "hue2"),
        P((0.0, 1.0), "recipe_strength", w=0.6), P((0.4, 1.0), "gloss", w=0.6),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        r = dict(KINDS.get(word, KINDS["car"]))
        r["kind"] = [word if word in KINDS else "car"]
        return r

    def _build(self, g: dict, word: str) -> Built:
        body_rgb = kit.tint(hsv(g["hue1"], g["sat"], g["val"]), "body")
        acc_rgb = kit.tint(hsv(g["hue2"], P((0.7, 0.9), "acc.s"), P((0.88, 1.0), "acc.v")), "acc")
        paint = kit.glossy("paint") if g["gloss"] > 0.5 else kit.matte("paint")
        glass_rgb = (P((0.12, 0.2), "gl.r"), P((0.24, 0.32), "gl.g"), P((0.34, 0.46), "gl.b"))
        L, ch, W = g["len"], g["ch_h"], g["width"]
        wr, ww = g["wheel_r"], g["wheel_w"]
        clear = wr * P((0.48, 0.62), "clear")
        y_ch = clear + ch / 2
        out: list[Part] = []
        chassis = prim.rounded_box(W, ch, L, g["round"], SEG_S * 2)
        chassis, _rc = shape_with_recipe(chassis, ["taper", "inflate", "squash"], "chassis.recipe", g["recipe_strength"] * P((0.1, 0.3), "recipe.k"), [2])
        chassis = kit.put(chassis, (0, y_ch, 0), (0, 0, 0), (1, 1, 1), "chassis", P((0.0, 1.0), "chassis.jam"))
        out.append(Part(kit.painted(chassis, body_rgb, "chassis.c"), paint, "chassis"))
        cab_len, cab_z, cab_h = g["cab_len"] * L, g["cab_pos"] * L, g["cab_h"]
        cab_w = W * P((0.88, 0.96), "cab.w")
        top_y = clear + ch
        cab_c = np.array([0.0, top_y + cab_h / 2 - P((0.01, 0.03), "cab.sink"), cab_z])
        cab = prim.rounded_box(cab_w, cab_h, cab_len, g["cab_round"], SEG_S * 2)
        cab, _rk = shape_with_recipe(cab, ["taper", "inflate", "squash"], "cab.recipe", g["recipe_strength"] * P((0.1, 0.3), "recipe.ck"), [1])
        cab = kit.put(cab, cab_c, (0, 0, 0), (1, 1, 1), "cab", P((0.0, 1.0), "cab.jam"))
        out.append(Part(kit.painted(cab, body_rgb, "cab.c"), paint, "cabin"))
        if g["cargo"]:
            cz = cab_z - cab_len / 2 - L * P((0.24, 0.3), "cargo.z")
            box = kit.put(prim.rounded_box(W * P((0.94, 1.0), "cargo.w"), cab_h * P((1.1, 1.4), "cargo.h"), L * P((0.44, 0.56), "cargo.l"), P((0.12, 0.3), "cargo.r"), SEG_S * 2),
                          (0, top_y + cab_h * P((0.55, 0.7), "cargo.y"), cz), (0, 0, 0), (1, 1, 1), "cargo")
            out.append(Part(kit.painted(box, lerp3(body_rgb, acc_rgb, P((0.35, 0.55), "cargo.mix")), "cargo.c"), paint, "cargo"))
        # windows on both sides + windshield
        n = int(g["win_n"]) if not g["cargo"] else min(int(g["win_n"]), 2)
        ws = g["win_style"]
        wh = cab_h * (P((0.5, 0.6), "win.h") if ws != "strip" else P((0.36, 0.44), "win.hs"))
        span = cab_len * P((0.82, 0.9), "win.span")
        wl = span / max(n, 1) * (P((0.72, 0.84), "win.fill") if ws != "strip" else 1.0)
        if ws == "strip":
            n, wl = 1, span
        depth = P((0.011, 0.016), "win.depth")
        for i in range(n):
            zc = cab_z - span / 2 + (i + 0.5) * span / n
            for sx in (-1.0, 1.0):
                w_mesh = parts.window(ws, (sx * cab_w / 2, cab_c[1] + P((0.005, 0.015), "win.y"), zc), wh, wl, depth, "win")
                out.append(Part(w_mesh.colored(kit.tint(glass_rgb, "win.c")), kit.glass("win.mat"), "window"))
        front_z = cab_z + cab_len / 2
        shield = kit.put(prim.rounded_box(cab_w * P((0.74, 0.82), "sh.w"), cab_h * P((0.55, 0.66), "sh.h"), P((0.025, 0.04), "sh.d"), P((0.3, 0.5), "sh.r"), SEG_S),
                         (0, cab_c[1], front_z), (0, 0, 0), (1, 1, 1), "shield", 0.0)
        out.append(Part(shield.colored(kit.tint(glass_rgb, "sh.c")), kit.glass("sh.mat"), "windshield"))
        # wheels
        axles = (L * P((0.27, 0.33), "wz.a"), -L * P((0.27, 0.33), "wz.b"))
        zs = axles if int(g["wheel_n"]) == FOUR_WHEELS else (L * P((0.31, 0.37), "wz.c"), -L * P((0.08, 0.14), "wz.d"), -L * P((0.31, 0.37), "wz.e"))
        for z in zs:
            for sx in (-1.0, 1.0):
                for wp in parts.wheel(g["wheel_style"], wr * P((0.95, 1.05), "wheel.k"), ww, acc_rgb, "wheel"):
                    out.append(Part(kit.put(wp.mesh, (sx * (W / 2 - ww * P((0.08, 0.16), "wheel.in")), wr, z), (0, 0 if sx > 0 else HALF_TURN, 0), (1, 1, 1), "wheel.p", 0.0), wp.material, wp.name))
        # lights and bumpers
        light_rgb = (P((0.95, 1.0), "lt.r"), P((0.9, 0.98), "lt.g"), P((0.62, 0.8), "lt.b"))
        tail_rgb = (P((0.85, 0.95), "tl.r"), P((0.06, 0.16), "tl.g"), P((0.06, 0.16), "tl.b"))
        if g["lights"] != "none":
            for sx in (-1.0, 1.0):
                out.append(parts.light(g["lights"], (sx * W * P((0.28, 0.36), "lt.x"), y_ch + ch * P((0.05, 0.15), "lt.y"), L / 2 - P((0.005, 0.015), "lt.z")), ch * P((0.1, 0.15), "lt.s"), "light", light_rgb))
                out.append(parts.light("round", (sx * W * P((0.29, 0.37), "tl.x"), y_ch + ch * P((0.05, 0.15), "tl.y"), -L / 2 + P((0.005, 0.015), "tl.z")), ch * P((0.1, 0.14), "tl.s"), "tail", tail_rgb))
        chrome = (P((0.78, 0.86), "ch.r"), P((0.8, 0.88), "ch.g"), P((0.82, 0.9), "ch.b"))
        for zz, on in ((L / 2, g["bumper"] in ("front", "both")), (-L / 2, g["bumper"] == "both")):
            if on:
                bm = kit.put(prim.rounded_box(W * P((1.0, 1.05), "bp.w"), ch * P((0.18, 0.27), "bp.h"), P((0.05, 0.09), "bp.d"), P((0.6, 0.9), "bp.r"), SEG_S),
                             (0, clear + ch * P((0.1, 0.16), "bp.y"), zz), (0, 0, 0), (1, 1, 1), "bumper", 0.0)
                out.append(Part(bm.colored(kit.tint(chrome, "bp.c")), kit.metal("bp.mat"), "bumper"))
        # stripes
        if g["stripe"] in ("side", "double"):
            offs = (0.0,) if g["stripe"] == "side" else (-ch * P((0.15, 0.21), "st.off"), ch * P((0.15, 0.21), "st.off2"))
            for off in offs:
                for sx in (-1.0, 1.0):
                    st = kit.put(prim.rounded_box(P((0.016, 0.026), "st.t"), ch * P((0.11, 0.17), "st.h"), L * P((0.96, 1.0), "st.l"), P((0.2, 0.4), "st.r"), SEG_S),
                                 (sx * (W / 2 + P((0.0, 0.004), "st.out")), y_ch + off, 0), (0, 0, 0), (1, 1, 1), "stripe", 0.0)
                    out.append(Part(st.colored(kit.tint(acc_rgb, "st.c")), paint, "stripe"))
        if g["stripe"] == "roof":
            rs = kit.put(prim.rounded_box(cab_w * P((0.14, 0.22), "rs.w"), P((0.016, 0.026), "rs.t"), cab_len * P((0.92, 0.99), "rs.l"), P((0.2, 0.4), "rs.r"), SEG_S),
                         (0, cab_c[1] + cab_h / 2 + P((0.002, 0.008), "rs.y"), cab_z), (0, 0, 0), (1, 1, 1), "roofstripe", 0.0)
            out.append(Part(rs.colored(kit.tint(acc_rgb, "rs.c")), paint, "stripe"))
        # roof accessories
        roof_y = cab_c[1] + cab_h / 2
        if g["roof"] == "rack":
            for sx in (-1.0, 1.0):
                rack = prim.tube(np.array([[sx * cab_w * P((0.32, 0.4), "rk.x"), roof_y + P((0.015, 0.03), "rk.y"), cab_z - cab_len * P((0.36, 0.44), "rk.a")],
                                           [sx * cab_w * P((0.32, 0.4), "rk.x2"), roof_y + P((0.015, 0.03), "rk.y2"), cab_z + cab_len * P((0.36, 0.44), "rk.b")]], float),
                                 P((0.011, 0.019), "rk.r"), SEG_S)
                out.append(Part(rack.colored((P((0.25, 0.35), "rk.c1"), P((0.25, 0.35), "rk.c2"), P((0.28, 0.38), "rk.c3"))), kit.metal("rk.mat"), "rack"))
        elif g["roof"] == "siren":
            sr = kit.put(prim.capsule(P((0.04, 0.06), "sn.r"), P((0.04, 0.08), "sn.l"), SEG_S, RING_XS), (0, roof_y + P((0.06, 0.09), "sn.y"), cab_z), (0, 0, 0), (1, 1, 1), "siren", 0.0)
            out.append(Part(sr.colored((P((0.9, 1.0), "sn.c1"), P((0.1, 0.2), "sn.c2"), P((0.1, 0.2), "sn.c3"))), kit.glow("sn.mat"), "siren"))
        elif g["roof"] == "sign":
            sg = kit.put(prim.rounded_box(P((0.18, 0.26), "sg.w"), P((0.06, 0.1), "sg.h"), P((0.08, 0.12), "sg.d"), P((0.4, 0.6), "sg.r"), SEG_S),
                         (0, roof_y + P((0.04, 0.06), "sg.y"), cab_z), (0, 0, 0), (1, 1, 1), "sign", 0.0)
            out.append(Part(sg.colored(kit.tint(acc_rgb, "sg.c")), kit.glow("sg.mat"), "sign"))
        elif g["roof"] == "antenna":
            an = prim.tube(np.array([[P((0.08, 0.12), "an.x"), roof_y, cab_z - cab_len * P((0.26, 0.34), "an.z")],
                                     [P((0.1, 0.14), "an.x2"), roof_y + P((0.25, 0.35), "an.h"), cab_z - cab_len * P((0.28, 0.36), "an.z2")]], float), P((0.006, 0.011), "an.r"), SEG_S)
            out.append(Part(an.colored((P((0.15, 0.25), "an.c1"), P((0.15, 0.25), "an.c2"), P((0.17, 0.27), "an.c3"))), kit.metal("an.mat"), "antenna"))
        # eyes on the windshield
        er = cab_h * P((0.24, 0.3), "eye.k") * g["eye_scale"]
        eye_pos = np.array([0.0, cab_c[1] + cab_h * P((0.0, 0.05), "eye.y"), front_z + P((0.008, 0.016), "eye.z")])
        out, ep, er2, eg, s = normalise(out, eye_pos, er, er * P((2.1, 2.5), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word})


register(Vehicle())
__all__ = ["KINDS", "Vehicle", "EPS"]
