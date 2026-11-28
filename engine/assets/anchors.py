"""Deterministic googly-eye head anchor (spec §4.2) + glyph geometry in *cap units*.

Everything here is Blender-free: glyphs are rasterised with PIL at a fixed high resolution and all
results are expressed in cap-height units (cap height = 1.0), origin at the glyph's pen origin on
the baseline (x right, y up). The Blender renderer consumes the same numbers, so anchors computed
here land exactly on the rendered letters.

Eye constants from the reference (spec §1.4): eye diameter d = 0.11·cap, pair centre spacing
0.9·d (so the pair is 1.9·d wide), eye centres 0.15·d below the top surface.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EYE_D = 0.11            # eye diameter / cap height
EYE_SPACING = 0.9       # centre spacing / d
EYE_SINK = 0.15         # eye-centre depth below the top surface / d
PAIR_W = EYE_D * (1 + EYE_SPACING)
PLATEAU_TOL = 0.04      # peak tolerance (cap units)
RAST_CAP_PX = 800       # rasterisation resolution: pixels per cap height
LOWER_DOTTED = "ij"


@dataclass(frozen=True)
class GlyphGeometry:
    glyph: str
    cap_units: float         # font units of one cap height (from 'H')
    xmin: float
    xmax: float
    ymin: float              # negative for descenders
    ymax: float
    x_height: float
    advance: float


@dataclass(frozen=True)
class Anchor:
    x: float                 # head x, cap units from the glyph origin
    y: float                 # eye-centre y, cap units above baseline
    top_y: float             # glyph top surface at head_x
    plateau: tuple[float, float]
    method: str              # "plateau_left40" | "plateau_centre" | "override"

    def to_json(self) -> dict:
        return asdict(self)


def _font(path: str | Path, cap_px: int = RAST_CAP_PX) -> tuple[ImageFont.FreeTypeFont, float]:
    """PIL font sized so that 1 cap height == cap_px pixels. Returns (font, px_per_cap)."""
    probe = ImageFont.truetype(str(path), 1000, layout_engine=ImageFont.Layout.BASIC)
    l, t, r, b = probe.getbbox("H", anchor="ls")
    cap_at_1000 = -t  # y up from baseline
    size = round(1000 * cap_px / cap_at_1000)
    f = ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)
    l, t, r, b = f.getbbox("H", anchor="ls")
    return f, float(-t)


def glyph_mask(font_path: str | Path, glyph: str, drop_dot: bool = False,
               pad: int = 40) -> tuple[np.ndarray, float, float, float]:
    """Binary mask of a glyph. Returns (mask, px_per_cap, x0_px, base_px): the pen origin of the
    glyph sits at pixel column ``x0_px`` and the baseline at pixel row ``base_px``.
    """
    f, ppc = _font(font_path)
    l, t, r, b = f.getbbox(glyph, anchor="ls")
    w, h = int(r - l + 2 * pad), int(b - t + 2 * pad)
    x0, base = pad - l, pad - t
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((x0, base), glyph, font=f, fill=255, anchor="ls")
    m = np.asarray(im) > 127
    if drop_dot and glyph in LOWER_DOTTED:
        m = _drop_dot(m, base, ppc, f, x0)
    return m, ppc, float(x0), float(base)


def _drop_dot(m: np.ndarray, base: float, ppc: float, f: ImageFont.FreeTypeFont,
              x0: float) -> np.ndarray:
    """Remove connected components lying entirely above the x-height (the i/j dot)."""
    from scipy import ndimage

    xh = _x_height_px(f)
    lab, n = ndimage.label(m)
    out = m.copy()
    for i in range(1, n + 1):
        ys = np.where((lab == i).any(1))[0]
        bottom_up = base - (ys.max() + 1)  # lowest pixel of the component, in px above baseline
        if bottom_up > xh * 1.02:
            out[lab == i] = False
    return out


def _x_height_px(f: ImageFont.FreeTypeFont) -> float:
    l, t, r, b = f.getbbox("x", anchor="ls")
    return float(-t)


@lru_cache(maxsize=4096)
def geometry(font_path: str, glyph: str, drop_dot: bool = False) -> GlyphGeometry:
    m, ppc, x0, base = glyph_mask(font_path, glyph, drop_dot)
    ys, xs = np.where(m)
    f, _ = _font(font_path)
    cap_units = 1.0
    return GlyphGeometry(
        glyph=glyph, cap_units=cap_units,
        xmin=float((xs.min() - x0) / ppc), xmax=float((xs.max() + 1 - x0) / ppc),
        ymin=float((base - (ys.max() + 1)) / ppc), ymax=float((base - ys.min()) / ppc),
        x_height=_x_height_px(f) / ppc, advance=float(f.getlength(glyph) / ppc))


def top_profile(mask: np.ndarray) -> np.ndarray:
    """top[x] = row index of the first filled pixel in column x (inf where the column is empty)."""
    has = mask.any(0)
    first = np.argmax(mask, axis=0).astype(np.float64)
    first[~has] = np.inf
    return first


def compute_anchor(font_path: str | Path, glyph: str, font_id: str | None = None,
                   overrides: dict | None = None) -> Anchor:
    """Spec §4.2. ``overrides[font_id][glyph] = {"x":..., "y":...}`` (cap units) always wins."""
    if overrides and font_id and glyph in overrides.get(font_id, {}):
        o = overrides[font_id][glyph]
        return Anchor(x=o["x"], y=o["y"], top_y=o.get("top_y", o["y"]),
                      plateau=tuple(o.get("plateau", (o["x"], o["x"]))), method="override")

    m, ppc, x0, base = glyph_mask(font_path, glyph, drop_dot=True)
    top = top_profile(m)
    finite = np.isfinite(top)
    top_up = np.where(finite, (base - top) / ppc, -np.inf)       # cap units above baseline
    max_top = float(top_up.max())
    near = top_up >= max_top - PLATEAU_TOL
    xs = np.where(near)[0]
    # left-most contiguous plateau (allow 1-px gaps from antialiasing)
    start = xs[0]
    end = start
    for x in xs[1:]:
        if x - end <= 2:
            end = x
        else:
            break
    px0, px1 = (start - x0) / ppc, (end + 1 - x0) / ppc
    width = px1 - px0
    if width >= PAIR_W:
        hx = px0 + 0.4 * width
        hx = min(max(hx, px0 + PAIR_W / 2), px1 - PAIR_W / 2)
        method = "plateau_left40"
    else:
        hx = (px0 + px1) / 2
        method = "plateau_centre"
    col = int(round(hx * ppc + x0))
    col = min(max(col, 0), len(top_up) - 1)
    top_y = float(top_up[col]) if np.isfinite(top_up[col]) else max_top
    hy = top_y - EYE_SINK * EYE_D
    return Anchor(x=float(hx), y=float(hy), top_y=top_y, plateau=(float(px0), float(px1)),
                  method=method)


def load_overrides(path: str | Path = "catalog/eye_anchor_overrides.json") -> dict:
    p = Path(path)
    return json.loads(p.read_text("utf-8")) if p.exists() else {}
