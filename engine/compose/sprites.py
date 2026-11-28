"""Sprite banks: letters (recolour at compose time), eyes/mouths, objects, captions.

Letters are stored as light passes (R=D, G=S, A) and recoloured per pixel in *linear* space:
``rgb_lin = colour_lin · D + S`` → sRGB → premultiplied (spec §5.1). Results are cached in an LRU
keyed by ``(font, glyph, view, colour, target_cap)`` with a byte budget (default 1.5 GB).
"""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.assets.letters import sprite_path
from engine.assets.pack import load_sprite
from engine.color import hex_to_linear
from engine.compose import imaging as I
from engine.config import ROOT

# linear→sRGB lookup (12-bit) — much faster than np.power per pixel
_LUT_N = 4096
_x = np.linspace(0, 1, _LUT_N + 1, dtype=np.float32)
LIN2SRGB = (np.where(_x <= 0.0031308, _x * 12.92, 1.055 * np.power(_x, 1 / 2.4) - 0.055)
            * 255.0).astype(np.float32)


def lin_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    idx = np.clip(lin * _LUT_N + 0.5, 0, _LUT_N).astype(np.int32)
    return LIN2SRGB[idx]


@dataclass
class Sprite:
    img: np.ndarray                      # premultiplied RGBA uint8
    origin: tuple[float, float]          # floor-contact / baseline-centre in sprite px
    head: tuple[float, float] | None = None
    scale: float = 1.0                   # px per native px used to produce this sprite
    cap_px: float = 0.0                  # cap height in this sprite's pixels

    @property
    def size(self) -> tuple[int, int]:
        return self.img.shape[1], self.img.shape[0]


class LRU:
    def __init__(self, budget_bytes: int):
        self.d: OrderedDict = OrderedDict()
        self.bytes = 0
        self.budget = budget_bytes

    def get(self, k):
        v = self.d.get(k)
        if v is not None:
            self.d.move_to_end(k)
        return v

    def put(self, k, v, nbytes: int):
        self.d[k] = v
        self.bytes += nbytes
        while self.bytes > self.budget and len(self.d) > 1:
            _, old = self.d.popitem(last=False)
            self.bytes -= int(getattr(old, "nbytes", 0) or old.img.nbytes)


class LetterBank:
    """Loads packed letter sprites, scales to the video's cap height, recolours, caches."""

    def __init__(self, cap_px_target: float, budget_gb: float = 1.5):
        self.cap_target = cap_px_target
        self.cache = LRU(int(budget_gb * 2**30))
        self.raw: dict[tuple, tuple] = {}
        self.meta: dict[tuple, dict] = {}

    def _load(self, font: str, glyph: str, view: str):
        key = (font, glyph, view)
        if key not in self.raw:
            p = sprite_path(font, glyph, view)
            D, S, A = load_sprite(p)
            m = json.loads((p.parent / "meta.json").read_text("utf-8"))
            self.meta[key] = m["views"][view] | {"anchor": m["anchor"], "geom": m["geom"]}
            s = self.cap_target / self.meta[key]["cap_px"]
            w, h = max(int(round(D.shape[1] * s)), 1), max(int(round(D.shape[0] * s)), 1)
            # premultiplied resize keeps edges clean
            DA, SA = D * A, S * A
            self.raw[key] = (cv2.resize(DA, (w, h), interpolation=cv2.INTER_AREA),
                             cv2.resize(SA, (w, h), interpolation=cv2.INTER_AREA),
                             cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA), s)
        return self.raw[key], self.meta[key]

    def get(self, font: str, glyph: str, colour: str, view: str = "front") -> Sprite:
        ck = (font, glyph, view, colour, round(self.cap_target, 1))
        hit = self.cache.get(ck)
        if hit is not None:
            return hit
        (DA, SA, A, s), m = self._load(font, glyph, view)
        col = hex_to_linear(colour)
        a = np.maximum(A, 1e-4)[..., None]
        lin = (col[None, None, :] * DA[..., None] + SA[..., None]) / a
        srgb = lin_to_srgb_u8(lin)
        rgb = np.clip(srgb * A[..., None] + 0.5, 0, 255).astype(np.uint8)
        img = np.dstack([rgb, np.clip(A * 255 + 0.5, 0, 255).astype(np.uint8)])
        sp = Sprite(img=img, origin=(m["origin_px"][0] * s, m["origin_px"][1] * s),
                    head=(m["head_px"][0] * s, m["head_px"][1] * s), scale=s,
                    cap_px=m["cap_px"] * s)
        self.cache.put(ck, sp, img.nbytes)
        return sp

    def geom(self, font: str, glyph: str, view: str = "front") -> dict:
        self._load(font, glyph, view)
        return self.meta[(font, glyph, view)]


class EyeBank:
    """Eye-white / pupil / mouth parts, resized to the on-screen eye diameter."""

    def __init__(self, root: Path | None = None):
        self.root = root or ROOT / "assets/eyes"
        self.meta = json.loads((self.root / "meta.json").read_text("utf-8"))
        self._raw: dict[str, np.ndarray] = {}
        self._sized: dict[tuple, np.ndarray] = {}

    def raw(self, name: str) -> np.ndarray:
        if name not in self._raw:
            self._raw[name] = I.load_png_premult(str(self.root / f"{name}.png"))
        return self._raw[name]

    def eye_diameter_native(self) -> float:
        return self.meta["eye_diameter_px"]

    def sized(self, name: str, eye_d: float, mouth: bool = False) -> np.ndarray:
        """Part scaled so the eye sphere is ``eye_d`` px across (mouths: width = 1.1·eye_d)."""
        key = (name, round(eye_d, 1))
        if key not in self._sized:
            src = self.raw(name)
            if mouth:   # mouth mesh spans 2 BU; its canvas uses mouth_ortho_scale
                px_per_bu = self.meta["canvas"] / self.meta["mouth_ortho_scale"]
                k = 1.1 * eye_d / (2 * px_per_bu)
            else:
                k = eye_d / self.eye_diameter_native()
            self._sized[key] = I.resize_premult(src, src.shape[1] * k, src.shape[0] * k)
        return self._sized[key]


class ObjectBank:
    """Turntable frames of a rendered object, scaled to a target on-screen height."""

    def __init__(self, word_id: str, target_h_px: float, root: Path | None = None, hue: float = 0.0):
        self.hue = hue
        self.root = (root or ROOT / "assets/objects") / word_id
        self.meta = json.loads((self.root / "meta.json").read_text("utf-8"))
        self.k = target_h_px / self.meta["height_px"]
        self.n = self.meta["frames"]
        self._frames: dict[int, np.ndarray] = {}

    def frame(self, i: int) -> Sprite:
        i %= self.n
        if i not in self._frames:
            raw = I.load_png_premult(str(self.root / f"frame_{i:02d}.png"))
            if abs(self.hue) > 0.5:                          # this video's colour of the object
                raw = I.rotate_hue(raw, self.hue)
            self._frames[i] = I.resize_premult(raw, raw.shape[1] * self.k, raw.shape[0] * self.k)
        o = self.meta["origin_px"]
        return Sprite(img=self._frames[i], origin=(o[0] * self.k, o[1] * self.k),
                      head=tuple(np.array(self.meta["face"]["head_px"][i % self.n]) * self.k),
                      scale=self.k, cap_px=self.meta["height_px"] * self.k)

    def face(self, i: int) -> tuple[float, float, float]:
        """(yaw_deg, head_x_px_rel_origin, head_y_px_rel_origin) for the *scaled* sprite."""
        h = self.meta["face"]["head_px"][i % self.n]
        o = self.meta["origin_px"]
        return (self.meta["face"]["yaw_deg"][i % self.n], (h[0] - o[0]) * self.k,
                (h[1] - o[1]) * self.k)

    @property
    def face_radius(self) -> float:
        return self.meta["face"]["radius_px"] * self.k


class TextBank:
    """Caption text → premultiplied RGBA sprites, cached by (text, colours)."""

    def __init__(self, font_path: Path, px: int):
        self.font = ImageFont.truetype(str(font_path), px)
        self.px = px
        self.cache: dict[tuple, Sprite] = {}

    def render(self, parts: list[tuple[str, tuple[int, int, int]]]) -> Sprite:
        key = tuple(parts)
        if key in self.cache:
            return self.cache[key]
        space = self.font.getlength(" ")
        widths = [self.font.getlength(t) for t, _ in parts]
        total = sum(widths) + space * (len(parts) - 1)
        asc, desc = self.font.getmetrics()
        pad = 6
        W, Hh = int(total + 2 * pad) + 2, asc + desc + 2 * pad
        # white matte → colour; draw each run on its own layer, outline for legibility
        layer = Image.new("L", (W, Hh), 0)
        rgb = np.zeros((Hh, W, 3), np.uint8)
        x = pad
        for (t, c), wd in zip(parts, widths, strict=True):
            m = Image.new("L", (W, Hh), 0)
            ImageDraw.Draw(m).text((x, pad), t, font=self.font, fill=255)
            ma = np.asarray(m) > 0
            rgb[ma] = c
            layer.paste(m, (0, 0), m)
            x += wd + space
        a = np.asarray(layer).astype(np.float32) / 255.0
        # soft white halo so text reads on any plate (the reference has none, but stays legible)
        halo = cv2.GaussianBlur(a, (0, 0), 1.6)
        halo_a = np.clip(halo * 0.65, 0, 1) * (1 - a)
        out = np.zeros((Hh, W, 4), np.float32)
        out[..., :3] = rgb.astype(np.float32) * a[..., None] + 255.0 * halo_a[..., None]
        out[..., 3] = (a + halo_a) * 255.0
        sp = Sprite(img=np.clip(out + 0.5, 0, 255).astype(np.uint8),
                    origin=(W / 2, pad + asc), scale=1.0, cap_px=float(self.px))
        self.cache[key] = sp
        return sp
