"""Stage genome (spec v3 section 4): a harmonious generated palette (analogous / complementary / triad / split rules),
a sky gradient with up to three procedural layers (clouds, hills, stars, stripes, dots), a glossy floor, a light rig and
the camera character (push-in, shake, drift). Nothing is loaded: every pixel is shader-generated.
"""
from __future__ import annotations

import colorsys

import numpy as np

from engine.color import delta_e_hex
from engine.render.letters3d import Stage
from engine.render.toy import Lights
from engine.unique.genome import C, F, H, Spec

SCHEMES = ["analogous", "complementary", "triad", "split"]
LAYER_TYPES = ["none", "clouds", "hills", "stars", "stripes", "dots"]
LAYER_ID = {n: i for i, n in enumerate(LAYER_TYPES)}

STAGE_SPEC = Spec([
    C("scheme", SCHEMES), H("base_hue", w=2.0), F("sky_sat", 0.22, 0.62), F("sky_val", 0.86, 1.0, w=0.5),
    F("horizon", 0.34, 0.52, w=0.6), F("glow_x", 0.15, 0.85, w=0.5), F("glow_y", 0.62, 0.92, w=0.4), F("glow_warm", 0.0, 1.0, w=0.6),
    C("layer1", LAYER_TYPES), C("layer2", LAYER_TYPES), C("layer3", LAYER_TYPES), F("layer_alpha", 0.35, 0.9, w=0.6),
    F("layer_scale", 0.7, 2.2, w=0.5), F("layer_y", 0.45, 0.8, w=0.5),
    C("floor_kind", ["plain", "plain", "checker", "stripes"]), F("floor_scale", 0.5, 1.7, w=0.5), F("floor_sat", 0.08, 0.38, w=0.6),
    F("floor_val", 0.8, 0.98, w=0.5), F("reflect", 0.3, 0.72, w=0.7),
    F("light_az", -0.9, 0.9, w=0.7), F("light_el", 0.7, 1.25, w=0.5), F("light_warm", 0.0, 1.0, w=0.5),
    F("push", 0.02, 0.12, w=0.4), F("shake", 0.0, 1.0, w=0.4), F("drift", 0.01, 0.12, w=0.4), F("cam_y", 0.55, 1.0, w=0.5),
])


def hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(h % 1.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1)))


def scheme_hues(base: float, scheme: str) -> list[float]:
    """Hues of the palette by classic harmony rules (turns, wrapped)."""
    if scheme == "analogous":
        return [base, base + 0.07, base - 0.07, base + 0.14]
    if scheme == "complementary":
        return [base, base + 0.5, base + 0.04, base + 0.54]
    if scheme == "triad":
        return [base, base + 1 / 3, base + 2 / 3, base + 0.04]
    return [base, base + 0.42, base + 0.58, base + 0.04]          # split complementary


def to_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(c) * 255)) for c in rgb))


def palette(g: dict) -> dict:
    """Palette derived from a stage genome: sky colours, floor, and ``accents`` (strong colours for letters/objects,
    each checked for contrast against the sky and the floor)."""
    hues = scheme_hues(g["base_hue"], g["scheme"])
    sat, val = g["sky_sat"], g["sky_val"]
    top = hsv(hues[0], sat * 1.15, val * 0.97)
    mid = hsv(hues[0] + 0.015, sat * 0.62, val)
    bot = hsv(hues[0] + 0.03, sat * 0.22, 1.0)
    floor = hsv(hues[0] + 0.02, g["floor_sat"], g["floor_val"])
    floor2 = hsv(hues[-1], g["floor_sat"] * 1.4, g["floor_val"] * 0.9)
    accents = []
    for h in hues:
        for sv in ((0.9, 0.92), (0.78, 0.98), (0.95, 0.78)):
            c = hsv(h, *sv)
            if delta_e_hex(to_hex(c), to_hex(mid)) >= 34 and delta_e_hex(to_hex(c), to_hex(floor)) >= 28:
                accents.append(c)
    if not accents:                                                # very saturated/dark sky: fall back to near-white/dark
        accents = [(0.98, 0.98, 1.0), (0.12, 0.1, 0.18)]
    return {"top": top, "mid": mid, "bot": bot, "floor": floor, "floor2": floor2, "accents": accents, "hues": hues}


def make_stage(g: dict, t: float = 0.0) -> tuple[Stage, dict]:
    pal = palette(g)
    hues = pal["hues"]
    lc = [hsv(hues[1], 0.25, 1.0), hsv(hues[2], 0.5, 0.95), hsv(hues[3], 0.35, 1.0)]
    layers = []
    for i, name in enumerate((g["layer1"], g["layer2"], g["layer3"])):
        tid = LAYER_ID[name]
        if tid == 0:
            continue
        y = float(np.clip(g["layer_y"] + 0.12 * (i - 1), 0.15, 0.9))
        col = lc[i] if name != "hills" else hsv(hues[0], 0.45, 0.78)
        layers.append((tid, col, (g["layer_scale"] * (1.0 + 0.5 * i), y, g["drift"] * (1 + i), g["layer_alpha"])))
    warm = g["light_warm"]
    key_col = (0.80 + 0.12 * warm, 0.76, 0.70 + 0.14 * (1 - warm))
    az = g["light_az"]
    stage = Stage(
        top=pal["top"], mid=pal["mid"], bot=pal["bot"], horizon=g["horizon"], glow=(g["glow_x"], g["glow_y"]),
        glow_col=(1.0, 0.92 + 0.05 * (1 - g["glow_warm"]), 0.78 + 0.2 * (1 - g["glow_warm"])),
        floor=pal["floor"], floor2=pal["floor2"], floor_kind=g["floor_kind"], floor_scale=g["floor_scale"],
        reflectivity=g["reflect"],
        lights=Lights(key_dir=(az, g["light_el"], 0.7), key_col=key_col, fill_col=tuple(0.35 + 0.3 * c for c in pal["mid"]),
                      sky=tuple(0.3 + 0.35 * c for c in pal["mid"]), ground=tuple(0.2 + 0.2 * c for c in pal["floor"])),
        eye=(0.0, g["cam_y"] + 0.25, 4.9), target=(0.0, 0.78, 0.0), fov=34.0, layers=layers, t=t)
    return stage, pal
