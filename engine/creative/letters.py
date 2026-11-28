"""Letter genome and builder (spec v3 sections 2 and 4): font x extrusion depth x bevel x material x colours, plus a random mild
operator recipe (bend / taper / inflate) that must keep the letter legible - judged by silhouette overlap with the original and,
when the shape changed a lot, by OCR (cached per font, glyph and operator bucket). Micro: bevel radius and depth jitter, colour
shifts, eye size and style are drawn fresh at every build.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.core.consts import BUCKET_AMOUNT, BUCKET_ANGLE, IOU_OK, RECIPE_TRIES
from engine.core.params import P
from engine.creative import kit
from engine.creative.eyes import EyeStyle, draw_eye_style
from engine.creative.recipe import apply_recipe, draw_recipe, sane
from engine.geom.grammar import hsv
from engine.geom.legibility import reads_mask
from engine.geom.material import Material
from engine.geom.silhouette import bounds_of, front_mask, iou
from engine.geom.text import font_paths, letter_mesh
from engine.render.letters3d import Part
from engine.render.toy import ToyRenderer
from engine.unique.genome import Spec

PATTERNS = ["solid", "solid", "gradient", "stripes", "dots", "speckle", "rainbow"]


def letter_spec() -> Spec:
    stems = sorted(p.stem for p in font_paths())
    return Spec([
        P(stems, "font", w=1.5), P((0.16, 0.5), "depth"), P((0.025, 0.09), "bevel", w=0.7), P(PATTERNS, "pattern"), P((1.6, 4.5), "pscale", w=0.5),
        P((-0.3, 0.3), "pphase", w=0.3), P.hue([(0.0, 1.0)], "tint_h", w=2.0), P((0.7, 0.98), "tint_s", w=0.6), P((0.8, 1.0), "tint_v", w=0.5),
        P.hue([(0.0, 1.0)], "col2_h", w=1.0), P((0.25, 0.9), "spec", w=0.6), P((20.0, 110.0), "shin", w=0.5), P((0.08, 0.4), "rim", w=0.4),
        P((0.85, 1.25), "eye_scale", w=0.5), P((-0.5, 0.5), "pupil_x", w=0.2), P((-0.4, 0.4), "pupil_y", w=0.2), P((0.0, 1.0), "op_strength", w=0.7),
    ])


@dataclass
class LetterBody:
    part: Part
    eye_xy: tuple[float, float]
    eye_radius: float
    eye_z: float
    depth: float
    eye_style: EyeStyle
    recipe: list


def _bucket(rec) -> str:
    parts = []
    for op, kw in rec:
        for k, v in kw.items():
            if isinstance(v, float):
                step = BUCKET_ANGLE if k.endswith("deg") else BUCKET_AMOUNT
                parts.append(f"{op}.{k}:{round(v / step)}")
    return "|".join(parts)


def legible_recipe(mesh, font, char: str, strength: float):
    """A random bend/taper/inflate recipe that keeps the letter readable (or none)."""
    if strength <= 0:
        return mesh, []
    b = bounds_of(mesh)
    m0 = front_mask(mesh, b)
    for _ in range(RECIPE_TRIES):
        rec = draw_recipe(["bend", "taper", "inflate"], "letter.recipe", strength, [1])
        out = apply_recipe(mesh, rec)
        if not sane(mesh, out):
            continue
        m1 = front_mask(out, b)
        if iou(m0, m1) >= IOU_OK or reads_mask(font, char, _bucket(rec), m1):
            return out, rec
    return mesh, []


def build_letter_body(tr: ToyRenderer, g: dict, char: str) -> LetterBody | None:
    """Call inside a ``build_context`` (micro draws)."""
    font = next(p for p in font_paths() if p.stem == g["font"])
    depth = g["depth"] * P((0.94, 1.06), "depth.jit")
    bevel = g["bevel"] * P((0.85, 1.15), "bevel.jit")
    m = letter_mesh(font, char, depth, bevel)
    if m is None:
        return None
    m, rec = legible_recipe(m, font, char, g["op_strength"] * P((0.15, 0.5), "op.scale"))
    ex, ey, ez = (float(v) for v in m.anchors["eye"])
    esize = float(m.anchors["eye_size"][0])
    es = draw_eye_style("eyes")
    r = float(np.clip(P((0.36, 0.44), "eye.k") * esize * g["eye_scale"] * es.size_mul, P((0.045, 0.06), "eye.lo"), P((0.14, 0.18), "eye.hi")))
    tint = kit.tint(hsv(g["tint_h"], g["tint_s"], g["tint_v"]), "tint")
    col2 = kit.tint(hsv(g["col2_h"], P((0.7, 0.9), "c2.s"), P((0.9, 1.0), "c2.v")), "col2")
    mat = Material(tint=tint, col2=col2, pattern=g["pattern"], pscale=g["pscale"], pphase=g["pphase"], spec=g["spec"], shin=g["shin"], rim=g["rim"])
    part = Part(tr.upload(m.colored((1, 1, 1))), mat)
    return LetterBody(part, (ex, ey), r, ez + r * P((0.25, 0.36), "eye.out"), depth, es, rec)
