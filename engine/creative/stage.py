"""Stage genome (spec v3 section 4): a harmonious palette generated in OKLCH by classic harmony rules (analogous /
complementary / triad / split), a sky gradient with up to three procedural layers (clouds, hills, stars, stripes, dots), a glossy
floor, a light rig (angle, colour temperature), fog and slow parallax drift. Meso parameters live in ``STAGE_SPEC`` (selected by
maximin); micro ones (layer colours, light colours, ...) are drawn per build. Nothing is loaded from disk.
"""
from __future__ import annotations

import colorsys

import numpy as np

from engine.color import delta_e_hex
from engine.core.oklch import hex_of, oklch_to_srgb
from engine.core.params import P
from engine.render.letters3d import Stage
from engine.render.toy import Lights
from engine.unique.genome import Spec

SCHEMES = ["analogous", "complementary", "triad", "split"]
LAYER_TYPES = ["none", "clouds", "hills", "stars", "stripes", "dots"]
LAYER_ID = {n: i for i, n in enumerate(LAYER_TYPES)}

STAGE_SPEC = Spec([
    P(SCHEMES, "scheme"), P.hue([(0.0, 1.0)], "base_hue", w=2.0), P((0.03, 0.12), "sky_chroma"), P((0.84, 0.97), "sky_light", w=0.5),
    P((0.34, 0.52), "horizon", w=0.6), P((0.15, 0.85), "glow_x", w=0.5), P((0.62, 0.92), "glow_y", w=0.4), P((0.0, 1.0), "glow_warm", w=0.6),
    P(LAYER_TYPES, "layer1"), P(LAYER_TYPES, "layer2"), P(LAYER_TYPES, "layer3"), P((0.35, 0.9), "layer_alpha", w=0.6),
    P((0.7, 2.2), "layer_scale", w=0.5), P((0.45, 0.8), "layer_y", w=0.5),
    P(["plain", "plain", "checker", "stripes"], "floor_kind"), P((0.5, 1.7), "floor_scale", w=0.5), P((0.01, 0.06), "floor_chroma", w=0.6),
    P((0.82, 0.97), "floor_light", w=0.5), P((0.3, 0.72), "reflect", w=0.7), P((-0.9, 0.9), "light_az", w=0.7), P((0.7, 1.25), "light_el", w=0.5),
    P((0.0, 1.0), "light_warm", w=0.5), P((0.0, 1.0), "drift", w=0.4), P((0.0, 1.0), "fog", w=0.4),
])


def scheme_hues(base: float, scheme: str) -> list[float]:
    """Hues (turns) of a palette by harmony rule; the offsets themselves are sampled within each rule's family."""
    a, b = P((0.05, 0.09), "harm.a"), P((0.11, 0.17), "harm.b")
    if scheme == "analogous":
        return [base, base + a, base - a, base + b]
    if scheme == "complementary":
        return [base, base + P((0.47, 0.53), "harm.c"), base + a * P((0.3, 0.6), "harm.d"), base + P((0.5, 0.58), "harm.e")]
    if scheme == "triad":
        return [base, base + P((0.31, 0.36), "harm.f"), base + P((0.64, 0.69), "harm.g"), base + a * P((0.3, 0.6), "harm.d")]
    return [base, base + P((0.39, 0.45), "harm.h"), base + P((0.55, 0.61), "harm.i"), base + a * P((0.3, 0.6), "harm.d")]


def palette(g: dict) -> dict:
    """Sky / floor colours and ``accents`` (strong colours for letters and objects, contrast-checked against sky and floor)."""
    hues = scheme_hues(g["base_hue"], g["scheme"])
    top = oklch_to_srgb(g["sky_light"] * P((0.9, 0.97), "pal.top"), g["sky_chroma"] * P((1.5, 2.2), "pal.topc"), hues[0])
    mid = oklch_to_srgb(g["sky_light"], g["sky_chroma"] * P((0.7, 1.0), "pal.midc"), hues[0] + P((0.005, 0.03), "pal.midh"))
    bot = oklch_to_srgb(g["sky_light"] * P((1.0, 1.04), "pal.bot"), g["sky_chroma"] * P((0.2, 0.5), "pal.botc"), hues[0] + P((0.01, 0.05), "pal.both"))
    floor = oklch_to_srgb(g["floor_light"], g["floor_chroma"], hues[0] + P((0.0, 0.04), "pal.fh"))
    floor2 = oklch_to_srgb(g["floor_light"] * P((0.86, 0.95), "pal.f2"), g["floor_chroma"] * P((1.2, 2.2), "pal.f2c"), hues[-1])
    accents = []
    for h in hues:
        for _ in range(P((3, 5), "pal.tries", integer=True)):
            c = oklch_to_srgb(P((0.55, 0.85), "acc.l"), P((0.12, 0.25), "acc.c"), h + P((-0.02, 0.02), "acc.h"))
            if delta_e_hex(hex_of(c), hex_of(mid)) >= P((30.0, 40.0), "acc.de1") and delta_e_hex(hex_of(c), hex_of(floor)) >= P((24.0, 32.0), "acc.de2"):
                accents.append(c)
    if not accents:                                                # very dark / saturated sky: guarantee readable accents
        accents = [oklch_to_srgb(P((0.97, 0.99), "acc.fl"), P((0.0, 0.02), "acc.fc"), hues[0]), oklch_to_srgb(P((0.2, 0.3), "acc.fd"), P((0.02, 0.06), "acc.fdc"), hues[0])]
    return {"top": top, "mid": mid, "bot": bot, "floor": floor, "floor2": floor2, "accents": accents, "hues": hues}


def make_stage(g: dict) -> tuple[Stage, dict]:
    pal = palette(g)
    hues = pal["hues"]
    lc = [oklch_to_srgb(P((0.9, 0.98), "lyr.l1"), P((0.01, 0.05), "lyr.c1"), hues[1]), oklch_to_srgb(P((0.75, 0.9), "lyr.l2"), P((0.04, 0.12), "lyr.c2"), hues[2]),
          oklch_to_srgb(P((0.88, 0.97), "lyr.l3"), P((0.02, 0.08), "lyr.c3"), hues[3])]
    layers = []
    for i, name in enumerate((g["layer1"], g["layer2"], g["layer3"])):
        tid = LAYER_ID[name]
        if tid == 0:
            continue
        y = float(np.clip(g["layer_y"] + P((-0.14, 0.14), f"lyr.y{i}"), P((0.12, 0.2), "lyr.ymin"), P((0.85, 0.92), "lyr.ymax")))
        col = lc[i] if name != "hills" else oklch_to_srgb(P((0.55, 0.78), "hill.l"), P((0.06, 0.14), "hill.c"), hues[0])
        layers.append((tid, col, (g["layer_scale"] * P((0.8, 1.4), f"lyr.s{i}"), y, P((0.01, 0.12), f"lyr.d{i}") * (0.5 + g["drift"]), g["layer_alpha"] * P((0.8, 1.1), f"lyr.a{i}"))))
    warm = g["light_warm"]
    key_col = (P((0.76, 0.9), "key.r") + P((0.0, 0.12), "key.rw") * warm, P((0.72, 0.8), "key.g"), P((0.66, 0.74), "key.b") + P((0.0, 0.14), "key.bw") * (1 - warm))
    lights = Lights(key_dir=(g["light_az"], g["light_el"], P((0.5, 0.9), "key.z")), key_col=key_col,
                    fill_col=tuple(P((0.3, 0.4), "fill.b") + P((0.25, 0.35), "fill.k") * c for c in pal["mid"]),
                    sky=tuple(P((0.25, 0.34), "amb.b") + P((0.3, 0.4), "amb.k") * c for c in pal["mid"]),
                    ground=tuple(P((0.16, 0.24), "gnd.b") + P((0.16, 0.24), "gnd.k") * c for c in pal["floor"]))
    stage = Stage(top=pal["top"], mid=pal["mid"], bot=pal["bot"], horizon=g["horizon"], glow=(g["glow_x"], g["glow_y"]),
                  glow_col=tuple(oklch_to_srgb(P((0.9, 0.98), "glow.l"), P((0.02, 0.1), "glow.c"), P((0.05, 0.14), "glow.warm") * g["glow_warm"] + P((0.5, 0.6), "glow.cool") * (1 - g["glow_warm"]))),
                  floor=pal["floor"], floor2=pal["floor2"], floor_kind=g["floor_kind"], floor_scale=g["floor_scale"], reflectivity=g["reflect"],
                  lights=lights, layers=layers, fog=g["fog"])
    return stage, pal


def to_hex(rgb) -> str:
    return hex_of(rgb)


def hue_turns(rgb) -> float:
    return colorsys.rgb_to_hsv(*rgb)[0]
