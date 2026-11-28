"""Stage: layout (spec §1.3 fractions), camera, cached background, particles, post.

Everything random (bokeh layout, confetti velocities, sparkle phases) is drawn **at construction**
from an explicit seeded Generator, so ``frame(f)`` is a pure function of ``f``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from engine.compose import imaging as I  # noqa: N812
from engine.compose.easing import ease_out_quad


@dataclass(frozen=True)
class Layout:
    """Frame-relative layout from the reference (spec §1.3)."""
    W: int = 1920
    H: int = 1080
    floor: float = 0.82            # letter baseline y / H
    cap: float = 0.62              # cap height / H (spec 0.55–0.60; measured ≈0.62–0.66 on the ref)
    obj_h: float = 0.52            # object largest dimension / H (ref character ≈0.46-0.5 H)
    caption_base: float = 0.955    # caption baseline y / H
    caption_size: float = 0.065    # caption font px / H (spec 0.035 reads as cap height; ref ≈0.065)
    p1_upper_x: float = 0.27
    p1_object_x: float = 0.68
    p2_upper_x: float = 0.22
    p2_lower_x: float = 0.76
    p2_object_x: float = 0.50

    @property
    def floor_y(self) -> float:
        return self.floor * self.H

    @property
    def cap_px(self) -> float:
        return self.cap * self.H

    def x(self, frac: float) -> float:
        return frac * self.W


@dataclass
class Camera:
    """Static telephoto camera with push-in zoom and brief landing shake (spec §13.5)."""
    W: int
    H: int
    zoom: float = 1.0
    shake: tuple[float, float] = (0.0, 0.0)
    pivot: tuple[float, float] = (0.5, 0.62)

    def matrix(self, parallax: float = 1.0) -> np.ndarray:
        """2×3 affine for layers at depth ``parallax`` (1 = the stage plane, <1 = far)."""
        z = 1.0 + (self.zoom - 1.0) * parallax
        cx, cy = self.pivot[0] * self.W, self.pivot[1] * self.H
        return np.array([[z, 0, cx * (1 - z) + self.shake[0] * parallax],
                         [0, z, cy * (1 - z) + self.shake[1] * parallax]], np.float64)

    def pt(self, x: float, y: float) -> tuple[float, float]:
        m = self.matrix()
        return m[0, 0] * x + m[0, 2], m[1, 1] * y + m[1, 2]


class Background:
    """High-key plate. The warped frame is cached per (zoom, shake, drift) — typically only the
    push-in changes it, so we reuse the identical array when the camera is unchanged."""

    def __init__(self, plate_bgr: np.ndarray, W: int, H: int, hue: float = 0.0):
        rgb = plate_bgr[..., ::-1]
        self.img = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        if abs(hue) > 0.5:                                   # a different colour every time the plate is used
            self.img = np.ascontiguousarray(I.rotate_hue(self.img, hue, sat=1.35))
        self.W, self.H = W, H
        self._key: tuple | None = None
        self._frame: np.ndarray | None = None

    @classmethod
    def from_file(cls, path: str, W: int, H: int, hue: float = 0.0) -> Background:
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(path)
        return cls(im, W, H, hue)

    def frame(self, cam: Camera, drift_px: float = 0.0) -> np.ndarray:
        key = (round(cam.zoom, 5), round(cam.shake[0], 2), round(cam.shake[1], 2),
               round(drift_px, 1))
        if key != self._key:
            m = cam.matrix(parallax=0.55)         # distant sky moves less (parallax)
            m[0, 2] += drift_px
            self._frame = cv2.warpAffine(self.img, m, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
            self._key = key
        return self._frame.copy()  # type: ignore[union-attr]


# ───────────────────────── particles ─────────────────────────
@dataclass
class Bokeh:
    """Floating soft dots that rise and pulse gently on the beat (spec §13.5)."""
    x: np.ndarray
    y: np.ndarray
    r: np.ndarray
    speed: np.ndarray
    phase: np.ndarray
    rgb: list[tuple[int, int, int]]
    base_alpha: np.ndarray
    _cache: dict = field(default_factory=dict)

    @classmethod
    def make(cls, rng: np.random.Generator, W: int, H: int, n: int = 16) -> Bokeh:
        pal = [(255, 255, 255), (190, 225, 255), (255, 220, 235), (215, 255, 240)]
        return cls(x=rng.uniform(0, W, n), y=rng.uniform(0.15 * H, 0.95 * H, n),
                   r=rng.uniform(0.012, 0.045, n) * H, speed=rng.uniform(4, 14, n),
                   phase=rng.uniform(0, math.tau, n),
                   rgb=[pal[int(i)] for i in rng.integers(0, len(pal), n)],
                   base_alpha=rng.uniform(0.18, 0.42, n))

    def draw(self, canvas: np.ndarray, f: int, fps: int, frames_per_beat: float,
             cam: Camera, boost: float = 1.0) -> None:
        H = canvas.shape[0]
        t = f / fps
        beat = 0.5 + 0.5 * math.cos(math.tau * (f / frames_per_beat))   # pulse on every beat
        m = cam.matrix(parallax=0.7)
        for i in range(len(self.x)):
            y = (self.y[i] - self.speed[i] * t) % (H * 1.1) - 0.05 * H
            x = self.x[i] + 8 * math.sin(t * 0.7 + self.phase[i])
            a = self.base_alpha[i] * (0.75 + 0.25 * beat * (0.5 + 0.5 * math.sin(self.phase[i])))
            d = int(self.r[i] * 2)
            key = (d, self.rgb[i])
            sp = self._cache.get(key)
            if sp is None:
                sp = self._cache[key] = I.disc_sprite(d, self.rgb[i], softness=0.55)
            sx, sy = m[0, 0] * x + m[0, 2], m[1, 1] * y + m[1, 2]
            M = I.affine((sp.shape[1] / 2, sp.shape[0] / 2), (sx, sy), m[0, 0], m[0, 0])
            I.draw(canvas, sp, M, opacity=min(a * boost, 1.0))


@dataclass
class Confetti:
    """Burst of coloured paper from ``origin`` at frame ``f0`` (spec §13.5, bar-2 end)."""
    f0: int
    origin: tuple[float, float]
    vx: np.ndarray
    vy: np.ndarray
    spin: np.ndarray
    size: np.ndarray
    rgb: list[tuple[int, int, int]]
    life: int = 46
    _cache: dict = field(default_factory=dict)

    @classmethod
    def make(cls, rng: np.random.Generator, f0: int, origin: tuple[float, float], H: int,
             colors: list[tuple[int, int, int]], n: int = 38) -> Confetti:
        ang = rng.uniform(math.radians(205), math.radians(335), n)
        sp = rng.uniform(0.012, 0.034, n) * H
        return cls(f0, origin, np.cos(ang) * sp, np.sin(ang) * sp, rng.uniform(-14, 14, n),
                   rng.uniform(0.010, 0.020, n) * H,
                   [colors[int(i)] for i in rng.integers(0, len(colors), n)])

    def draw(self, canvas: np.ndarray, f: int, cam: Camera, H: int) -> None:
        u = f - self.f0
        if not 0 <= u < self.life:
            return
        g = 0.0020 * H
        fade = 1.0 - ease_out_quad(max(u - self.life * 0.6, 0) / (self.life * 0.4))
        m = cam.matrix()
        for i in range(len(self.vx)):
            x = self.origin[0] + self.vx[i] * u * 1.5
            y = self.origin[1] + self.vy[i] * u * 1.5 + 0.5 * g * u * u
            s = int(self.size[i])
            key = (s, self.rgb[i])
            sp = self._cache.get(key)
            if sp is None:
                rgb = np.empty((s, max(s // 2, 2), 3), np.uint8)
                rgb[:] = self.rgb[i]
                sp = self._cache[key] = I.to_premult(rgb, np.ones(rgb.shape[:2], np.float32))
            flip = abs(math.cos(0.4 * u + i))               # paper flutter (scaleY)
            M = I.affine((sp.shape[1] / 2, sp.shape[0] / 2), (m[0, 0] * x + m[0, 2],
                         m[1, 1] * y + m[1, 2]), 1.0, max(flip, 0.15), self.spin[i] * u)
            I.draw(canvas, sp, M, opacity=fade)


@dataclass
class Sparkles:
    """Orbiting 4-point stars that scale/rotate in and out (spec §5.2 Sparkle)."""
    center: tuple[float, float]
    radius: float
    phase: np.ndarray
    size: np.ndarray
    f_start: int
    f_end: int
    rgb: tuple[int, int, int] = (255, 244, 200)
    _cache: dict = field(default_factory=dict)

    @classmethod
    def make(cls, rng: np.random.Generator, center, radius, f_start, f_end, n=6) -> Sparkles:
        return cls(center, radius, rng.uniform(0, math.tau, n), rng.uniform(0.03, 0.06, n),
                   f_start, f_end)

    def draw(self, canvas: np.ndarray, f: int, cam: Camera, H: int) -> None:
        if not self.f_start <= f < self.f_end:
            return
        m = cam.matrix()
        for i, ph in enumerate(self.phase):
            life = 0.5 + 0.5 * math.sin(f * 0.33 + ph * 3)       # scale in/out
            if life < 0.08:
                continue
            ang = ph + f * 0.03
            x = self.center[0] + math.cos(ang) * self.radius * (0.75 + 0.25 * math.sin(ph))
            y = self.center[1] + math.sin(ang * 1.3) * self.radius * 0.7
            d = int(self.size[i] * H)
            sp = self._cache.get(d)
            if sp is None:
                sp = self._cache[d] = I.star4_sprite(d, self.rgb)
            M = I.affine((sp.shape[1] / 2, sp.shape[0] / 2), (m[0, 0] * x + m[0, 2],
                         m[1, 1] * y + m[1, 2]), life, life, math.degrees(ang) * 0.8)
            I.draw(canvas, sp, M, opacity=min(life * 1.4, 1.0))
