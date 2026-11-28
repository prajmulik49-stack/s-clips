"""vehicle: car, bus, truck, van, jeep ... (spec v3 section 3).

Identity (kept per kind): a bus is long with a full-length cabin, many windows and four or six wheels; a car has a
short cabin on a longer chassis, a truck a cab plus a cargo box, a jeep is boxy and tall. Free (varied): proportions,
roundness, wheel size/style/count, window style/count, lights, bumpers, stripes, roof accessories, colours.
Orientation: length along z, front at +z (the eyes sit on the windshield and look at the camera in a 3/4 view).
"""
from __future__ import annotations

import numpy as np

from engine.geom import primitives as P
from engine.geom.grammar import Built, Grammar, Part, hsv, normalise, place, register
from engine.geom.material import Material
from engine.unique.genome import B, C, F, H, Spec

KINDS: dict[str, dict] = {
    "car": {"len": (1.4, 1.9), "ch_h": (0.28, 0.4), "width": (0.62, 0.8), "cab_len": (0.42, 0.6), "cab_h": (0.24, 0.36),
            "cab_pos": (-0.18, 0.02), "cargo": [False], "win_n": [2, 3, 4], "wheel_n": [4]},
    "bus": {"len": (2.1, 2.7), "ch_h": (0.42, 0.55), "width": (0.7, 0.88), "cab_len": (0.88, 0.98), "cab_h": (0.3, 0.42),
            "cab_pos": (-0.02, 0.02), "cargo": [False], "win_n": [5, 6, 7, 8], "wheel_n": [4, 4, 6], "win_style": ["square", "arch", "strip"]},
    "truck": {"len": (1.7, 2.3), "ch_h": (0.3, 0.42), "width": (0.7, 0.86), "cab_len": (0.25, 0.34), "cab_h": (0.3, 0.42),
              "cab_pos": (0.3, 0.4), "cargo": [True], "win_n": [1, 2], "wheel_n": [4, 6]},
    "van": {"len": (1.5, 1.9), "ch_h": (0.38, 0.5), "width": (0.7, 0.85), "cab_len": (0.7, 0.9), "cab_h": (0.28, 0.4),
            "cab_pos": (-0.05, 0.05), "cargo": [False], "win_n": [2, 3, 4], "wheel_n": [4]},
    "jeep": {"len": (1.3, 1.7), "ch_h": (0.3, 0.42), "width": (0.7, 0.85), "cab_len": (0.5, 0.7), "cab_h": (0.3, 0.42),
             "cab_pos": (-0.1, 0.05), "cargo": [False], "win_n": [2, 3], "wheel_n": [4], "wheel_r": (0.19, 0.27)},
}
GLASS = (0.16, 0.28, 0.40)


def wheel_parts(r: float, w: float, style: str, body_rgb, rim_rgb) -> list[Part]:
    tyre = place(P.lathe(np.array([[0, -w / 2], [r * 0.82, -w / 2], [r, -w * 0.32], [r, w * 0.32], [r * 0.82, w / 2], [0, w / 2]]), 28,
                         cap_ends=False), rot_deg=(0, 0, 90))
    parts = [Part(tyre.colored((0.12, 0.12, 0.14)), Material(spec=0.25, shin=20, rim=0.1), "tyre")]
    if style != "plain":
        rim = place(P.lathe(np.array([[0, -w * 0.52], [r * 0.58, -w * 0.52], [r * 0.58, w * 0.52], [0, w * 0.52]]), 24, cap_ends=False),
                    rot_deg=(0, 0, 90))
        parts.append(Part(rim.colored(rim_rgb), Material(spec=0.8, shin=80), "rim"))
    if style in ("hub", "star"):
        hub = place(P.sphere(1.0, 8, 12), (0, 0, 0), scl=(w * 0.62, r * 0.22, r * 0.22))
        parts.append(Part(hub.colored((0.9, 0.9, 0.92)), Material(spec=0.9, shin=90), "hub"))
    if style == "star":
        for i in range(5):
            spoke = place(P.rounded_box(w * 1.08, r * 0.13, r * 0.52, 0.5, 10), (0, 0, 0), (i * 72, 0, 0))
            spoke = place(spoke, (0, 0, 0))
            parts.append(Part(spoke.colored((0.85, 0.86, 0.9)), Material(spec=0.8, shin=70), "spoke"))
    return parts


class Vehicle(Grammar):
    name = "vehicle"
    spec = Spec([
        C("kind", list(KINDS), w=0.0001),
        F("len", 1.2, 2.8), F("ch_h", 0.26, 0.56), F("width", 0.6, 0.9, w=0.6), F("round", 0.12, 0.7),
        F("cab_len", 0.25, 0.98), F("cab_h", 0.22, 0.44), F("cab_pos", -0.2, 0.42, w=0.7), F("cab_round", 0.2, 0.9, w=0.6),
        B("cargo", 0.5),
        F("wheel_r", 0.13, 0.28), F("wheel_w", 0.08, 0.16, w=0.5), C("wheel_n", [4, 6], w=0.6),
        C("wheel_style", ["plain", "rim", "hub", "star"]),
        C("win_style", ["round", "square", "strip", "arch"]), C("win_n", [1, 2, 3, 4, 5, 6, 7, 8]),
        C("lights", ["round", "square", "none"], w=0.7), C("bumper", ["none", "front", "both"], w=0.6),
        C("stripe", ["none", "side", "roof", "double"]), C("roof", ["none", "rack", "siren", "sign", "antenna"]),
        H("hue1"), F("sat", 0.55, 1.0, w=0.5), F("val", 0.7, 1.0, w=0.5), H("hue2"), F("gloss", 0.4, 1.0, w=0.6),
        F("eye_scale", 0.85, 1.3, w=0.5), F("eye_gap", 0.85, 1.25, w=0.4), F("pupil_x", -0.7, 0.7, w=0.2), F("pupil_y", -0.6, 0.5, w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        k = KINDS.get(word, KINDS["car"])
        r = {kk: v for kk, v in k.items()}
        r["kind"] = [word if word in KINDS else "car"]
        return r

    def build(self, g: dict, word: str) -> Built:
        body_rgb = hsv(g["hue1"], g["sat"], g["val"])
        acc_rgb = hsv(g["hue2"], 0.8, 0.95)
        paint = Material(spec=g["gloss"], shin=70, rim=0.25)
        L, ch, W = g["len"], g["ch_h"], g["width"]
        wr, ww = g["wheel_r"], g["wheel_w"]
        clear = wr * 0.55
        y_ch = clear + ch / 2
        parts: list[Part] = []
        chassis = place(P.rounded_box(W, ch, L, g["round"], 26), (0, y_ch, 0))
        parts.append(Part(chassis.colored(body_rgb), paint, "chassis"))
        # cargo box (truck) or cabin
        cab_len = g["cab_len"] * L
        cab_z = g["cab_pos"] * L
        cab_h = g["cab_h"]
        cab_w = W * 0.92
        top_y = clear + ch
        cab_c = np.array([0.0, top_y + cab_h / 2 - 0.02, cab_z])
        cab = place(P.rounded_box(cab_w, cab_h, cab_len, g["cab_round"], 24), cab_c)
        parts.append(Part(cab.colored(body_rgb), paint, "cabin"))
        if g["cargo"]:
            cz = cab_z - cab_len / 2 - L * 0.27
            box = place(P.rounded_box(W * 0.98, cab_h * 1.25, L * 0.5, 0.2, 20), (0, top_y + cab_h * 0.62, cz))
            parts.append(Part(box.colored(lerp(body_rgb, acc_rgb, 0.45)), paint, "cargo"))
        # windows on both sides + windshield
        n = int(g["win_n"]) if not g["cargo"] else min(int(g["win_n"]), 2)
        ws = g["win_style"]
        wh = cab_h * (0.55 if ws != "strip" else 0.4)
        span = cab_len * 0.86
        wl = span / max(n, 1) * (0.78 if ws != "strip" else 1.0)
        if ws == "strip":
            n, wl = 1, span
        for i in range(n):
            zc = cab_z - span / 2 + (i + 0.5) * span / n
            for sx in (-1.0, 1.0):
                if ws == "round":
                    win = place(P.sphere(1.0, 10, 16), (sx * cab_w / 2, cab_c[1] + 0.01, zc), scl=(0.012, min(wh, wl) * 0.5, min(wh, wl) * 0.5))
                elif ws == "arch":
                    win = place(P.rounded_box(0.026, wh, wl, 0.9, 12), (sx * cab_w / 2, cab_c[1] + 0.01, zc))
                else:
                    win = place(P.rounded_box(0.026, wh, wl, 0.35, 12), (sx * cab_w / 2, cab_c[1] + 0.01, zc))
                parts.append(Part(win.colored(GLASS), Material(spec=0.95, shin=100, rim=0.35), "window"))
        front_z = cab_z + cab_len / 2
        shield = place(P.rounded_box(cab_w * 0.78, cab_h * 0.6, 0.03, 0.4, 12), (0, cab_c[1] + 0.0, front_z))
        parts.append(Part(shield.colored(GLASS), Material(spec=0.95, shin=100, rim=0.3), "windshield"))
        # wheels
        zs = {4: (L * 0.3, -L * 0.3), 6: (L * 0.34, -L * 0.1, -L * 0.34)}[int(g["wheel_n"])]
        for z in zs:
            for sx in (-1.0, 1.0):
                for p in wheel_parts(wr, ww, g["wheel_style"], body_rgb, acc_rgb):
                    parts.append(Part(place(p.mesh, (sx * (W / 2 - ww * 0.12), wr, z), (0, 0 if sx > 0 else 180, 0)), p.material, p.name))
        # lights, bumpers
        if g["lights"] != "none":
            for sx in (-1.0, 1.0):
                hl = (P.sphere(1.0, 8, 12) if g["lights"] == "round" else P.rounded_box(1.0, 0.7, 0.5, 0.4, 8))
                hl = place(hl, (sx * W * 0.32, y_ch + ch * 0.1, L / 2 - 0.01), scl=(ch * 0.12, ch * 0.12, ch * 0.08))
                parts.append(Part(hl.colored((1.0, 0.95, 0.7)), Material(spec=0.9, shin=90, emit=0.6), "headlight"))
                tl = place(P.sphere(1.0, 8, 12), (sx * W * 0.33, y_ch + ch * 0.1, -L / 2 + 0.01), scl=(ch * 0.16, ch * 0.16, ch * 0.1))
                parts.append(Part(tl.colored((0.9, 0.1, 0.1)), Material(spec=0.7, emit=0.3), "taillight"))
        if g["bumper"] in ("front", "both"):
            parts.append(Part(place(P.rounded_box(W * 1.02, ch * 0.22, 0.07, 0.8, 10), (0, clear + ch * 0.12, L / 2)).colored((0.82, 0.83, 0.86)),
                               Material(spec=0.9, shin=80), "bumper"))
        if g["bumper"] == "both":
            parts.append(Part(place(P.rounded_box(W * 1.02, ch * 0.22, 0.07, 0.8, 10), (0, clear + ch * 0.12, -L / 2)).colored((0.82, 0.83, 0.86)),
                               Material(spec=0.9, shin=80), "bumper"))
        # stripes
        if g["stripe"] in ("side", "double"):
            for off in ((0.0,) if g["stripe"] == "side" else (-ch * 0.18, ch * 0.18)):
                for sx in (-1.0, 1.0):
                    st = place(P.rounded_box(0.02, ch * 0.14, L * 1.0, 0.3, 8), (sx * (W / 2 + 0.002), y_ch + off, 0))
                    parts.append(Part(st.colored(acc_rgb), paint, "stripe"))
        if g["stripe"] == "roof":
            parts.append(Part(place(P.rounded_box(cab_w * 0.18, 0.02, cab_len * 0.96, 0.3, 8), (0, cab_c[1] + cab_h / 2 + 0.005, cab_z)).colored(acc_rgb), paint, "stripe"))
        # roof accessories
        roof_y = cab_c[1] + cab_h / 2
        if g["roof"] == "rack":
            for sx in (-1.0, 1.0):
                parts.append(Part(P.tube(np.array([[sx * cab_w * 0.36, roof_y + 0.02, cab_z - cab_len * 0.4], [sx * cab_w * 0.36, roof_y + 0.02, cab_z + cab_len * 0.4]], float), 0.015, 8).colored((0.3, 0.3, 0.34)), Material(spec=0.6), "rack"))
        elif g["roof"] == "siren":
            parts.append(Part(place(P.capsule(0.05, 0.06, 12, 5), (0, roof_y + 0.07, cab_z)).colored((0.95, 0.15, 0.15)), Material(spec=0.8, emit=0.5), "siren"))
        elif g["roof"] == "sign":
            parts.append(Part(place(P.rounded_box(0.22, 0.08, 0.1, 0.5, 10), (0, roof_y + 0.05, cab_z)).colored((1.0, 0.85, 0.15)), Material(spec=0.6, emit=0.3), "sign"))
        elif g["roof"] == "antenna":
            parts.append(Part(P.tube(np.array([[0.1, roof_y, cab_z - cab_len * 0.3], [0.12, roof_y + 0.3, cab_z - cab_len * 0.32]], float), 0.008, 6).colored((0.2, 0.2, 0.22)), Material(spec=0.5), "antenna"))
        # eyes on the windshield
        er = cab_h * 0.27 * g["eye_scale"]
        eye_pos = np.array([0.0, cab_c[1] + cab_h * 0.02, front_z + 0.012])
        parts, ep, er2, eg, s = normalise(parts, eye_pos, er, er * 2.3 * g["eye_gap"])
        return Built(parts, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word})


def lerp(a, b, t):
    return tuple(float(x * (1 - t) + y * t) for x, y in zip(a, b, strict=True))


register(Vehicle())
__all__ = ["KINDS", "Vehicle"]
