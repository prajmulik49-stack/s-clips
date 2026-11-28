"""Caption text as a GL texture: Pillow draws the words (two colours, soft outline), the GPU draws a quad."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.config import ROOT

CAPTION_FONT = ROOT / "assets/fonts/fredoka.ttf"


def text_image(parts: list[tuple[str, tuple[float, float, float]]], px: int = 120, font: Path = CAPTION_FONT, stroke: int | None = None) -> Image.Image:
    f = ImageFont.truetype(str(font), px)
    space = f.getlength(" ")
    widths = [f.getlength(t) for t, _ in parts]
    total = sum(widths) + space * (len(parts) - 1)
    asc, desc = f.getmetrics()
    pad = int(px * 0.18)
    im = Image.new("RGBA", (int(total) + 2 * pad, asc + desc + 2 * pad), (0, 0, 0, 0))
    out = ImageDraw.Draw(im)
    x = pad
    for (t, rgb), w in zip(parts, widths, strict=True):
        col = tuple(int(round(c * 255)) for c in rgb)
        out.text((x, pad), t, font=f, fill=(255, 255, 255, 255), stroke_width=stroke if stroke is not None else max(3, px // 14), stroke_fill=(255, 255, 255, 255))
        out.text((x, pad), t, font=f, fill=(*col, 255))
        x += w + space
    return im


def make_texture(ctx, parts, px: int = 120, font: Path = CAPTION_FONT, stroke: int | None = None) -> tuple[object, float]:
    """-> (moderngl texture, aspect = width/height). Straight RGBA, linear filtered."""
    import moderngl
    im = text_image(parts, px, font, stroke)
    # premultiplied-friendly edge: fill transparent pixels' colour with the nearest text colour is unnecessary here
    # (the overlay shader uses straight alpha)
    tex = ctx.texture(im.size, 4, np.asarray(im).tobytes())
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    return tex, im.size[0] / im.size[1]
