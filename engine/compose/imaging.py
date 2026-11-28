"""2-D imaging primitives for the compositor (spec §5.1).

Conventions
* Canvas: ``uint8`` RGB (H, W, 3), sRGB.
* Sprites: **premultiplied** ``uint8`` RGBA (h, w, 4), sRGB.  Premultiplied alpha makes
  ``warpAffine`` interpolation and over-blending exact (no dark fringes).
* Only the sprite's bounding box (ROI) is warped and blended — never the full frame.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

Array = np.ndarray


# ───────────────────────────── transforms ─────────────────────────────
def affine(anchor: tuple[float, float], pos: tuple[float, float], sx: float = 1.0,
           sy: float = 1.0, rot_deg: float = 0.0, shear_x: float = 0.0) -> Array:
    """2×3 matrix mapping sprite pixels → canvas: translate(pos)·rotate·shear·scale·translate(−anchor).

    ``anchor`` is the sprite point that lands on ``pos`` and about which scale/rotation act —
    squash & stretch are therefore anchored at the baseline, not the centre (spec §5.2 Land).
    """
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    # rotation is clockwise-positive on screen (y down)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    S = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float64)
    K = np.array([[1.0, shear_x], [0.0, 1.0]], dtype=np.float64)
    L = R @ K @ S
    t = np.array(pos, dtype=np.float64) - L @ np.array(anchor, dtype=np.float64)
    return np.hstack([L, t[:, None]])


def compose(M2: Array, M1: Array) -> Array:
    """Return M2∘M1 for 2×3 affines (apply M1 first)."""
    A2 = np.vstack([M2, [0, 0, 1]])
    A1 = np.vstack([M1, [0, 0, 1]])
    return (A2 @ A1)[:2]


def corners_bbox(M: Array, w: int, h: int, pad: int = 2) -> tuple[int, int, int, int]:
    pts = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64) @ M.T
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    return int(x0), int(y0), int(x1), int(y1)


# ───────────────────────────── sprite construction ─────────────────────────────
def to_premult(rgb: Array, alpha: Array) -> Array:
    """rgb uint8 (h,w,3) + alpha float 0..1 or uint8 → premultiplied uint8 RGBA."""
    a = alpha.astype(np.float32) / (255.0 if alpha.dtype == np.uint8 else 1.0)
    out = np.empty(rgb.shape[:2] + (4,), np.uint8)
    out[..., :3] = np.clip(rgb.astype(np.float32) * a[..., None] + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def load_png_premult(path: str) -> Array:
    """8-bit sRGB RGBA straight-alpha PNG → premultiplied RGBA."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.dtype == np.uint16:
        im = (im >> 8).astype(np.uint8)
    rgb = im[..., [2, 1, 0]]
    return to_premult(rgb, im[..., 3])


def resize_premult(sp: Array, w: int, h: int) -> Array:
    return cv2.resize(sp, (max(int(w), 1), max(int(h), 1)), interpolation=cv2.INTER_AREA)


def scale_alpha(sp: Array, k: float) -> Array:
    return cv2.convertScaleAbs(sp, alpha=k)


# ───────────────────────────── drawing ─────────────────────────────
def _over(roi: Array, src: Array) -> None:
    """roi = src + roi·(1 − src.a), in place. src premultiplied RGBA (same size)."""
    inv = 255 - src[..., 3]
    inv3 = cv2.merge([inv, inv, inv])
    cv2.add(src[..., :3], cv2.multiply(roi, inv3, scale=1 / 255.0), dst=roi)


def over_rgba(dst: Array, src: Array) -> None:
    """dst = src over dst, both premultiplied RGBA (same shape), in place."""
    inv = 255 - src[..., 3]
    inv4 = cv2.merge([inv, inv, inv, inv])
    cv2.add(src, cv2.multiply(dst, inv4, scale=1 / 255.0), dst=dst)


def draw(canvas: Array, sprite: Array, M: Array, opacity: float = 1.0, *,
         blur_x: int = 0, fade: tuple[float, float] | None = None,
         interp: int = cv2.INTER_LINEAR) -> tuple[int, int, int, int] | None:
    """Warp ``sprite`` by M and blend over ``canvas`` within the sprite's bbox only.

    blur_x : horizontal motion-blur kernel length in px (WhipExit)
    fade   : (y_start, y_len) vertical alpha ramp 1→0 starting at canvas row y_start (reflection)
    Returns the drawn bbox (x0, y0, x1, y1) or None if fully off-screen.
    """
    H, W = canvas.shape[:2]
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = corners_bbox(M, w, h)
    if blur_x > 1:
        x0, x1 = x0 - blur_x, x1 + blur_x
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if cx1 <= cx0 or cy1 <= cy0 or opacity <= 0.003:
        return None
    Mr = M.copy()
    Mr[0, 2] -= cx0
    Mr[1, 2] -= cy0
    dst = cv2.warpAffine(sprite, Mr, (cx1 - cx0, cy1 - cy0), flags=interp,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if blur_x > 1:
        dst = cv2.blur(dst, (int(blur_x), 1))
    if fade is not None:
        ys = np.arange(cy0, cy1, dtype=np.float32)
        ramp = np.clip(1.0 - (ys - fade[0]) / max(fade[1], 1.0), 0.0, 1.0)[:, None, None]
        dst = (dst.astype(np.float32) * ramp).astype(np.uint8)
    if opacity < 0.999:
        dst = cv2.convertScaleAbs(dst, alpha=opacity)
    _over(canvas[cy0:cy1, cx0:cx1], dst)
    return cx0, cy0, cx1, cy1


def draw_samples(canvas: Array, sprite: Array, Ms: list[Array], opacity: float = 1.0) -> None:
    """Average several sub-frame poses of one sprite (shutter motion blur), blend once."""
    H, W = canvas.shape[:2]
    h, w = sprite.shape[:2]
    boxes = [corners_bbox(M, w, h) for M in Ms]
    x0 = max(min(b[0] for b in boxes), 0)
    y0 = max(min(b[1] for b in boxes), 0)
    x1 = min(max(b[2] for b in boxes), W)
    y1 = min(max(b[3] for b in boxes), H)
    if x1 <= x0 or y1 <= y0:
        return
    acc = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    for M in Ms:
        Mr = M.copy()
        Mr[0, 2] -= x0
        Mr[1, 2] -= y0
        acc += cv2.warpAffine(sprite, Mr, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    acc *= opacity / len(Ms)
    _over(canvas[y0:y1, x0:x1], np.clip(acc + 0.5, 0, 255).astype(np.uint8))


# ───────────────────────────── derived sprites ─────────────────────────────
def contact_shadow(sprite: Array, squash: float = 0.035, blur_frac: float = 0.022,
                   strength: float = 0.42, origin_y: float | None = None) -> tuple[Array, float]:
    """Soft floor shadow made *from the sprite's alpha* (spec §4.1: squash flat, blur, ~35 % opacity).

    Only the band touching the floor (bottom ~12 % of the sprite) defines the footprint, so a
    letter A casts two foot-shaped blobs and an apple one oval — not a full-width bar.
    Returns (premultiplied black RGBA sprite, anchor_y): ``anchor_y`` is the row that sits on the floor.
    """
    a = sprite[..., 3].astype(np.float32) / 255.0
    h, w = a.shape
    oy = h if origin_y is None else int(origin_y)
    band_h = max(int(0.12 * oy), 4)
    band = a[max(oy - band_h, 0):max(oy, 1)]
    foot = band.mean(0)                                   # column coverage of the footprint, 0..1
    sh_h = max(int(round(squash * oy)), 8)
    pad = max(int(blur_frac * w * 2.5), 6)
    img = np.zeros((sh_h + 2 * pad, w + 2 * pad), np.float32)
    ys = np.linspace(-1, 1, sh_h, dtype=np.float32)[:, None]
    img[pad:pad + sh_h, pad:pad + w] = foot[None, :] * np.clip(1 - ys**2, 0, 1) ** 0.6
    img = cv2.GaussianBlur(img, (0, 0), max(blur_frac * w, 2.0))
    img = img / max(float(img.max()), 1e-3) * 0.9          # normalise: darkest at the contact
    out = np.zeros(img.shape + (4,), np.uint8)
    out[..., 3] = np.clip(img * strength * 255.0, 0, 255).astype(np.uint8)
    return out, img.shape[0] / 2.0


def reflection_sprite(sprite: Array, blur_px: float = 2.0) -> Array:
    """Softly blurred copy used for the floor reflection (drawn with a mirrored transform; the
    vertical fade is applied at draw time relative to the floor line)."""
    return cv2.GaussianBlur(sprite, (0, 0), blur_px) if blur_px > 0 else sprite


def disc_sprite(diam: int, rgb: tuple[int, int, int], softness: float = 0.35,
                alpha: float = 1.0) -> Array:
    """Soft round dot (bokeh / confetti seed)."""
    d = max(int(diam), 2)
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    r = np.hypot(xx - (d - 1) / 2, yy - (d - 1) / 2) / (d / 2)
    a = np.clip((1.0 - r) / max(softness, 1e-3), 0, 1) * alpha
    rgbv = np.empty((d, d, 3), np.uint8)
    rgbv[:] = rgb
    return to_premult(rgbv, a)


def star4_sprite(size: int, rgb: tuple[int, int, int]) -> Array:
    """4-point sparkle star (spec §5.2 Sparkle): two thin crossed lobes + soft core."""
    d = max(int(size), 8)
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    x = (xx - (d - 1) / 2) / (d / 2)
    y = (yy - (d - 1) / 2) / (d / 2)
    lobe = np.maximum(np.clip(1 - (np.abs(x) * 6.0 + np.abs(y) * 1.0), 0, 1),
                      np.clip(1 - (np.abs(y) * 6.0 + np.abs(x) * 1.0), 0, 1))
    core = np.clip(1 - np.hypot(x, y) * 2.4, 0, 1) ** 1.5
    a = np.clip(lobe + core, 0, 1)
    rgbv = np.empty((d, d, 3), np.uint8)
    rgbv[:] = rgb
    return to_premult(rgbv, a)


def vignette_mask(w: int, h: int, strength: float = 0.18) -> Array:
    """uint8 multiplier (255 = no change). Radial falloff, gentle."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / math.sqrt(2)
    m = 1.0 - strength * np.clip((r - 0.55) / 0.45, 0, 1) ** 2
    return np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8)


def apply_vignette(canvas: Array, mask: Array) -> None:
    cv2.multiply(canvas, cv2.merge([mask, mask, mask]), dst=canvas, scale=1 / 255.0)


def apply_bloom(canvas: Array, threshold: int = 244, strength: float = 0.10, down: int = 4) -> None:
    """Cheap bloom: threshold highlights, downsample, blur, upsample, add."""
    H, W = canvas.shape[:2]
    small = cv2.resize(canvas, (W // down, H // down), interpolation=cv2.INTER_AREA)
    lum = small.max(2)
    mask = np.clip((lum.astype(np.int16) - threshold) * (255.0 / max(255 - threshold, 1)), 0, 255)
    bright = (small.astype(np.float32) * (mask[..., None] / 255.0)).astype(np.uint8)
    bright = cv2.GaussianBlur(bright, (0, 0), 6)
    up = cv2.resize(bright, (W, H), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(canvas, 1.0, up, strength, 0, dst=canvas)


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rotate_hue(img: np.ndarray, deg: float, sat: float = 1.0) -> np.ndarray:
    """CSS-style hue rotation on the RGB channels of an (H, W, >=3) array (RGB order; works on premultiplied RGBA
    too because the rotation is linear). ``sat`` > 1 pushes colours away from grey."""
    if abs(deg) < 0.5 and abs(sat - 1.0) < 1e-3:
        return img
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    m = np.array([[0.213 + 0.787 * c - 0.213 * s, 0.715 - 0.715 * c - 0.715 * s, 0.072 - 0.072 * c + 0.928 * s],
                  [0.213 - 0.213 * c + 0.143 * s, 0.715 + 0.285 * c + 0.140 * s, 0.072 - 0.072 * c - 0.283 * s],
                  [0.213 - 0.213 * c - 0.787 * s, 0.715 - 0.715 * c + 0.715 * s, 0.072 + 0.928 * c + 0.072 * s]],
                 np.float32)
    if abs(sat - 1.0) > 1e-3:
        lum = np.array([[0.2126, 0.7152, 0.0722]] * 3, np.float32)
        m = (lum + (np.eye(3, dtype=np.float32) - lum) * sat) @ m
    f = img.astype(np.float32)
    f[..., :3] = f[..., :3] @ m.T
    top = 255.0 if img.dtype == np.uint8 else (1.0 if float(f[..., :3].max()) <= 1.5 else 255.0)
    f = np.clip(f, 0, top)
    if f.shape[-1] == 4:                                       # premultiplied RGBA: colour never exceeds alpha
        f[..., :3] = np.minimum(f[..., :3], f[..., 3:4])
    return f.astype(img.dtype)
