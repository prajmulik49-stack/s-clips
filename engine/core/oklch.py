"""OKLCH colour space (Björn Ottosson's OKLab): perceptual lightness / chroma / hue, so colour micro-shifts and palettes
behave evenly across hues. Pure numpy/python; structural matrices only."""
from __future__ import annotations

import math

import numpy as np

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1I = np.linalg.inv(_M1)
_M2I = np.linalg.inv(_M2)


def _to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb_to_oklch(rgb) -> tuple[float, float, float]:
    """sRGB 0..1 -> (L 0..1, C ~0..0.4, h in turns 0..1)."""
    lms = _M1 @ _to_linear(np.asarray(rgb, np.float64))
    lab = _M2 @ np.cbrt(lms)
    return float(lab[0]), float(math.hypot(lab[1], lab[2])), float((math.atan2(lab[2], lab[1]) / math.tau) % 1.0)


def oklch_to_srgb(L: float, C: float, h: float) -> tuple[float, float, float]:
    """Out-of-gamut colours are brought in by reducing chroma (keeps lightness and hue)."""
    for _ in range(24):
        a, b = C * math.cos(h * math.tau), C * math.sin(h * math.tau)
        lms = (_M2I @ np.array([L, a, b])) ** 3
        lin = _M1I @ lms
        if lin.min() >= -1e-4 and lin.max() <= 1.0001:
            break
        C *= 0.93
    return tuple(float(x) for x in _to_srgb(lin))


def shift(rgb, dh: float, dc: float, dl: float) -> tuple[float, float, float]:
    """Micro colour shift: hue (turns), chroma and lightness offsets applied in OKLCH."""
    L, C, h = srgb_to_oklch(rgb)
    return oklch_to_srgb(float(np.clip(L + dl, 0.02, 0.99)), max(C + dc, 0.0), (h + dh) % 1.0)


def hex_of(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb))
