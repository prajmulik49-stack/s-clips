"""Perceptual fingerprint of a rendered object (spec v3 section 1): a 64-bit dHash of a small silhouette+colour
thumbnail. Two objects whose hashes are within a small Hamming distance look alike even if their genomes differ."""
from __future__ import annotations

import cv2
import numpy as np


def _scalar(img_rgb: np.ndarray) -> np.ndarray:
    """One channel that separates both shape and colour: Lab L + 1.2 a + 0.8 b (red/green/yellow differ, not only light/dark)."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 0] + 1.2 * (lab[..., 1] - 128.0) + 0.8 * (lab[..., 2] - 128.0)


def dhash64(img_rgb: np.ndarray, bg_rgb: tuple[int, int, int] | None = None) -> int:
    """dHash on a 9x8 downscale of the object thumbnail. ``img_rgb`` is uint8 (H, W, 3); the object should be
    framed the same way for every comparison (the tools render it centred, filling the frame)."""
    small = cv2.resize(_scalar(img_rgb), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def too_similar(h: int, history: list[int], min_distance: int = 10) -> bool:
    """True when ``h`` is within ``min_distance`` bits of any stored hash."""
    return any(hamming(h, x) < min_distance for x in history)
