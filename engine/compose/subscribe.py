"""Original 'subscribe' end-card animation (derived spec §15.5): button pops in → cursor glides over →
click (button squash) → 'SUBSCRIBED' + bell rings. Drawn procedurally (no brand logo or asset).

``draw(canvas, beats, ...)`` is a pure function of ``beats`` = beats since the animation started
(continuous beat position), so it follows the song's real tempo.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.compose import easing as E
from engine.compose import imaging as I  # noqa: N812
from engine.config import ROOT

RED, GREY, WHITE = (226, 38, 52), (150, 154, 164), (255, 255, 255)
_CACHE: dict = {}


def _font(px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(ROOT / "assets/fonts/fredoka.ttf"), px)


def _button(w: int, h: int, text: str, color: tuple[int, int, int]) -> np.ndarray:
    key = ("btn", w, h, text, color)
    if key in _CACHE:
        return _CACHE[key]
    ss = 2
    im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((6 * ss, 8 * ss, (w - 6) * ss, (h - 4) * ss), radius=h * ss // 2, fill=(0, 0, 0, 70))
    d.rounded_rectangle((4 * ss, 4 * ss, (w - 8) * ss, (h - 10) * ss), radius=h * ss // 2, fill=(*color, 255))
    d.rounded_rectangle((12 * ss, 10 * ss, (w - 16) * ss, (h // 2) * ss), radius=h * ss // 3, fill=(255, 255, 255, 40))
    f = _font(int(h * 0.42 * ss))
    tw = d.textlength(text, font=f)
    d.text(((w * ss - tw) / 2 - 2 * ss, h * ss * 0.30), text, font=f, fill=(255, 255, 255, 255))
    im = im.resize((w, h), Image.LANCZOS)
    a = np.asarray(im)
    out = I.to_premult(a[..., :3], a[..., 3])
    _CACHE[key] = out
    return out


def _bell(sz: int) -> np.ndarray:
    key = ("bell", sz)
    if key in _CACHE:
        return _CACHE[key]
    ss = 2
    im = Image.new("RGBA", (sz * ss, sz * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = sz * ss // 2
    gold = (255, 205, 40, 255)
    d.pieslice((c - sz * ss * 0.34, sz * ss * 0.10, c + sz * ss * 0.34, sz * ss * 0.80), 180, 360, fill=gold)
    d.rectangle((c - sz * ss * 0.34, sz * ss * 0.45, c + sz * ss * 0.34, sz * ss * 0.72), fill=(255, 205, 40, 255))
    d.rounded_rectangle((c - sz * ss * 0.42, sz * ss * 0.68, c + sz * ss * 0.42, sz * ss * 0.78), radius=ss * 6,
                        fill=(240, 175, 20, 255))
    d.ellipse((c - sz * ss * 0.09, sz * ss * 0.76, c + sz * ss * 0.09, sz * ss * 0.94), fill=(200, 140, 20, 255))
    d.ellipse((c - sz * ss * 0.05, sz * ss * 0.04, c + sz * ss * 0.05, sz * ss * 0.14), fill=(240, 175, 20, 255))
    d.ellipse((c - sz * ss * 0.20, sz * ss * 0.2, c - sz * ss * 0.08, sz * ss * 0.40), fill=(255, 255, 255, 110))
    im = im.resize((sz, sz), Image.LANCZOS)
    a = np.asarray(im)
    out = I.to_premult(a[..., :3], a[..., 3])
    _CACHE[key] = out
    return out


def _cursor(sz: int) -> np.ndarray:
    key = ("cur", sz)
    if key in _CACHE:
        return _CACHE[key]
    ss = 3
    im = Image.new("RGBA", (sz * ss, sz * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pts = [(0.08, 0.04), (0.08, 0.78), (0.30, 0.60), (0.46, 0.94), (0.60, 0.88), (0.45, 0.55), (0.74, 0.55)]
    poly = [(x * sz * ss, y * sz * ss) for x, y in pts]
    d.polygon(poly, fill=(255, 255, 255, 255), outline=(20, 20, 24, 255), width=ss * 3)
    im = im.resize((sz, sz), Image.LANCZOS)
    a = np.asarray(im)
    out = I.to_premult(a[..., :3], a[..., 3])
    _CACHE[key] = out
    return out


def timeline(beats: float) -> dict:
    """Pure state at ``beats`` since start (documented timing = unit-tested)."""
    pop = E.ease_out_back(E.clamp01(beats / 0.8), 2.2)
    cur_u = E.ease_in_out_cubic(E.clamp01((beats - 1.0) / 2.0))
    click = 3.0                                          # the click lands on a beat
    pressing = click <= beats < click + 0.18
    subscribed = beats >= click + 0.15
    bell_t = max(beats - (click + 0.3), 0.0)
    bell_rot = 28.0 * math.exp(-bell_t * 1.6) * math.sin(bell_t * 11.0) if subscribed else 0.0
    squash = 0.90 if pressing else 1.0
    return {"pop": pop, "cursor_u": cur_u, "pressing": pressing, "subscribed": subscribed,
            "bell_rot": bell_rot, "squash": squash,
            "ripple": E.clamp01((beats - click) / 0.6) if beats >= click else 0.0}


def draw(canvas: np.ndarray, beats: float, center: tuple[float, float] | None = None, opacity: float = 1.0) -> None:
    H, W = canvas.shape[:2]
    st = timeline(beats)
    if st["pop"] <= 0.01:
        return
    cx, cy = center or (W * 0.5, H * 0.42)
    bw, bh = int(W * 0.30), int(H * 0.115)
    btn = _button(bw, bh, "SUBSCRIBED" if st["subscribed"] else "SUBSCRIBE", GREY if st["subscribed"] else RED)
    s = st["pop"] * st["squash"]
    bx = cx - (0.08 * W if st["subscribed"] else 0.0)
    M = I.affine((bw / 2, bh / 2), (bx, cy), s * (1.0 + (1 - st["squash"]) * 0.8), s)
    I.draw(canvas, btn, M, opacity=opacity)
    if st["subscribed"]:                                   # bell, ringing
        bell = _bell(int(H * 0.14))
        Mb = I.affine((bell.shape[1] / 2, bell.shape[0] * 0.12), (cx + bw * 0.62, cy - bh * 0.25), 1.0, 1.0,
                      st["bell_rot"])
        I.draw(canvas, bell, Mb, opacity=opacity)
    if st["ripple"] > 0 and st["ripple"] < 1:
        r = int(bh * (0.3 + 1.2 * st["ripple"]))
        ov = canvas.copy()
        cv2.circle(ov, (int(cx + bw * 0.05), int(cy)), r, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.55 * (1 - st["ripple"]), canvas, 1 - 0.55 * (1 - st["ripple"]), 0, dst=canvas)
    # cursor glides in from the lower right, then rests on the button
    cur = _cursor(int(H * 0.11))
    start = (W * 0.82, H * 0.80)
    end = (cx + bw * 0.08, cy + bh * 0.05)
    u = st["cursor_u"]
    pos = (start[0] + (end[0] - start[0]) * u, start[1] + (end[1] - start[1]) * u - math.sin(math.pi * u) * H * 0.05)
    if beats >= 1.0:
        Mc = I.affine((cur.shape[1] * 0.08, cur.shape[0] * 0.04), pos, 0.92 if st["pressing"] else 1.0,
                      0.92 if st["pressing"] else 1.0)
        I.draw(canvas, cur, Mc, opacity=opacity)
