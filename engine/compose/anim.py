"""Animation primitives (spec §5.2 + §13.1). Pure functions of the frame number — no state, no RNG.

Frame counts are at 30 fps. Every function documents the expectation its unit test asserts
(tests/test_anim.py was written first, frame by frame).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from engine.compose import easing as E

# ───────────────────────── constants straight from the spec ─────────────────────────
DROP_START_H = -0.6         # DropIn start y (× frame height, above the frame)
DROP_FRAMES = 9
DROP_TILT_DEG = -8.0
SQUASH = (1.10, 0.86)       # (scaleX, scaleY) 2 f
STRETCH = (0.97, 1.05)      # 2 f
SETTLE_ZETA, SETTLE_HZ = 0.35, 6.0
ANTICIPATION = 0.92         # crouch scaleY for 3 f before jumps / exits
WHIP_FRAMES = 6
WHIP_DX_W = -1.1
SWAY_DEG = 3.0
BOB_H = 0.015
POP_KEYS = ((0, 0.0), (4, 1.2), (7, 0.92), (10, 1.0))   # ObjectPop: 0→1.2→0.92→1 over 10 f
PARADE_HOLD = 3
PARADE_TRAVEL = 24
PARADE_RELEASE_BEATS = 2
WIPE_FRAMES = 5


@dataclass(frozen=True)
class Pose:
    x: float
    y: float                    # baseline anchor (floor contact) in world px
    rot: float = 0.0            # degrees, clockwise on screen
    sx: float = 1.0
    sy: float = 1.0
    opacity: float = 1.0
    height: float = 0.0         # px above the floor → shadow/reflection scaling
    blur_x: int = 0
    airborne: bool = False
    landing: bool = False       # True on the single frame of impact (SFX / shake / eye accel)


# ───────────────────────── DropIn + Land ─────────────────────────
def drop_in(f: int, f0: int, x: float, y_floor: float, H: float, fall: int = DROP_FRAMES,
            impact: float = 1.0) -> Pose | None:
    """Letter falls from y = −0.6 H over ``fall`` frames with easeInQuad, tilting −8° → 0°, then
    squash (2 f) → stretch (2 f) → spring settle (ζ = 0.35, 6 Hz). Returns None before ``f0``.

    Test expectations: f0 → y = −0.6 H, rot −8°; f0+fall → y = floor (landing frame, sy = SQUASH_y);
    y strictly increasing while falling; settle ends within 0.5 % of 1.0 after ~30 f.
    """
    if f < f0:
        return None
    u = f - f0
    y0 = DROP_START_H * H
    if u < fall:                                   # falling
        p = E.ease_in_quad(u / fall)
        y = E.lerp(y0, y_floor, p)
        return Pose(x, y, rot=DROP_TILT_DEG * (1 - p), airborne=True,
                    height=max(y_floor - y, 0.0))
    v = u - fall                                   # frames since impact
    sq = (E.lerp(1.0, SQUASH[0], impact), E.lerp(1.0, SQUASH[1], impact))
    st = (E.lerp(1.0, STRETCH[0], impact), E.lerp(1.0, STRETCH[1], impact))
    if v < 2:                                      # squash
        k = E.ease_out_quad((v + 1) / 2)
        sx, sy = E.lerp(1.0, sq[0], k), E.lerp(1.0, sq[1], k)
    elif v < 4:                                    # stretch (rebound)
        k = E.ease_out_quad((v - 1) / 2)
        sx, sy = E.lerp(sq[0], st[0], k), E.lerp(sq[1], st[1], k)
    else:                                          # spring settle around 1.0
        t = (v - 4) / 30.0
        r = E.spring_response(t, SETTLE_ZETA, SETTLE_HZ)
        sy = 1.0 + (st[1] - 1.0) * (1.0 - r)
        sx = 1.0 + (st[0] - 1.0) * (1.0 - r)
    return Pose(x, y_floor, rot=0.0, sx=sx, sy=sy, landing=(v == 0))


def land_frame(f0: int, fall: int = DROP_FRAMES) -> int:
    return f0 + fall


# ───────────────────────── Anticipation / Whip ─────────────────────────
def anticipation(f: int, f_go: int, frames: int = 3, k: float = ANTICIPATION) -> tuple[float, float]:
    """Crouch (scaleY → 0.92, scaleX → 1/0.92^.5) over the ``frames`` before ``f_go``."""
    if f_go - frames <= f < f_go:
        p = E.ease_out_quad((f - (f_go - frames) + 1) / frames)
        sy = E.lerp(1.0, k, p)
        return 1.0 / math.sqrt(sy), sy
    return 1.0, 1.0


def whip_dx(f: int, f0: int, W: float, frames: int = WHIP_FRAMES) -> tuple[float, int]:
    """Whole-scene translate −1.1 W over ``frames`` with easeInCubic. Returns (dx, blur_px)."""
    if f < f0:
        return 0.0, 0
    p = E.ease_in_cubic((f - f0) / frames)
    dx = WHIP_DX_W * W * p
    prev = WHIP_DX_W * W * E.ease_in_cubic((f - 1 - f0) / frames)
    return dx, int(min(abs(dx - prev) * 0.5, 0.25 * W))


# ───────────────────────── Sway / bob ─────────────────────────
def sway(f: int, f_start: int, frames_per_beat: float, phase: int = 0, H: float = 1080.0,
         amp_deg: float = SWAY_DEG, bob: float = BOB_H) -> tuple[float, float]:
    """(rot°, dy px). Rotation ±3° sinusoid with period 2 beats; −1.5 % H bob at every beat that
    eases back (easeOutQuad). Neighbouring letters pass opposite ``phase`` (0 / 1)."""
    if f < f_start:
        return 0.0, 0.0
    t = (f - f_start) / frames_per_beat
    rot = amp_deg * math.sin(math.pi * t + math.pi * phase)            # period = 2 beats
    frac = t - math.floor(t)
    dy = -bob * H * (1.0 - E.ease_out_quad(frac))
    return rot, dy


# ───────────────────────── Objects ─────────────────────────
def pop_scale(u: float) -> float:
    """ObjectPop scale at frame offset ``u`` (0..10): keyframes 0 → 1.2 → 0.92 → 1, smooth."""
    if u <= POP_KEYS[0][0]:
        return 0.0
    if u >= POP_KEYS[-1][0]:
        return 1.0
    for (a, va), (b, vb) in zip(POP_KEYS[:-1], POP_KEYS[1:], strict=True):
        if a <= u < b:
            return E.lerp(va, vb, E.ease_in_out_quad((u - a) / (b - a)) if va > 0 else
                          E.ease_out_cubic((u - a) / (b - a)))
    return 1.0


def hop(f: int, f_start: int, period: int, height: float, impact_squash: float = 0.9
        ) -> tuple[float, float, float, float]:
    """Object hop on a parabola every ``period`` frames. Returns (dy, sx, sy, rot_lean).

    Frames: 3 f anticipation crouch (lean back) → flight (parabola, stretch) → 2 f landing squash.
    dy ≤ 0 (up). Never linear: pure parabola (spec §13.1 *arcs*).
    """
    if f < f_start:
        return 0.0, 1.0, 1.0, 0.0
    u = (f - f_start) % period
    crouch, land = 3, 2
    flight = period - crouch - land
    if u < crouch:
        s = E.ease_out_quad((u + 1) / crouch)
        return 0.0, E.lerp(1.0, 1.06, s), E.lerp(1.0, ANTICIPATION, s), -4.0 * s
    if u < crouch + flight:
        t = (u - crouch) / flight
        dy = -height * 4.0 * t * (1.0 - t)
        stretch = 1.0 + 0.05 * math.sin(math.pi * t)
        return dy, 1.0 / math.sqrt(stretch), stretch, E.lerp(-4.0, 3.0, t)
    v = u - crouch - flight
    k = 1.0 - v / land
    return 0.0, E.lerp(1.0, 1.0 + (1 - impact_squash), k), E.lerp(1.0, impact_squash, k), 0.0


# ───────────────────────── Parade ─────────────────────────
def parade_x(f: int, f_release: int, W: float, fall: int = DROP_FRAMES) -> float | None:
    """Letter drops in at x = 0.25 W, holds 3 f after landing, then travels to 1.15 W over 24 f at
    constant speed (the one linear motion in the engine, spec §13.1)."""
    if f < f_release:
        return None
    t0 = f_release + fall + PARADE_HOLD
    if f < t0:
        return 0.25 * W
    return E.lerp(0.25 * W, 1.15 * W, min((f - t0) / PARADE_TRAVEL, 1.0))


# ───────────────────────── Caption ─────────────────────────
def shimmer_pair(f: int, f_start: int, frames_per_beat: float, a: str, b: str) -> tuple[str, str]:
    """Two-colour swap on every beat (spec §5.2 CaptionShimmer): (letter colour, word colour)."""
    k = int(max(f - f_start, 0) // frames_per_beat)
    return (a, b) if k % 2 == 0 else (b, a)


# ───────────────────────── Camera ─────────────────────────
def push_in(f: int, n: int, total: float = 0.04) -> float:
    """Slow push-in 1.00 → 1.04 across the block (spec §13.5), easeInOut."""
    return 1.0 + total * E.ease_in_out_quad(f / max(n - 1, 1))


def shake_offset(f: int, f_land: int, signs: tuple[float, float], amp: float = 3.0,
                 frames: int = 3) -> tuple[float, float]:
    """2–3 px camera shake for 3 frames after a heavy landing (deterministic alternating signs)."""
    k = f - f_land
    if 0 <= k < frames:
        a = amp * (1.0 - k / frames)
        return signs[0] * a * (1 if k % 2 == 0 else -1), signs[1] * a * 0.6 * (1 if k % 2 else -1)
    return 0.0, 0.0


# ───────────────────────── ShapeWipe ─────────────────────────
WIPE_COLORS = ((0, 200, 220), (255, 210, 0), (232, 52, 72), (255, 255, 255))  # cyan, yellow, red, white


def wipe_masks(p: float, W: int, H: int, angle_deg: float = 62.0
               ) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal multi-colour band wipe, computed in numpy (no asset licence).

    Returns (reveal_mask float32 0..1: 1 where the *new* clip shows, bands uint8 RGBA premult).
    p∈[0,1]: progress. Four bands lead the reveal edge (cyan, yellow, red, white).
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    th = math.radians(angle_deg)
    u = (xx * math.cos(th) + yy * math.sin(th))
    u = (u - u.min()) / (u.max() - u.min())
    span = 1.0 + 0.30
    edge = p * span                              # leading edge position
    band_w = 0.075
    reveal = (u < edge - 4 * band_w).astype(np.float32)
    bands = np.zeros((H, W, 4), np.uint8)
    for i, col in enumerate(WIPE_COLORS):
        lo = edge - (i + 1) * band_w
        hi = edge - i * band_w
        m = (u >= lo) & (u < hi)
        bands[m] = (*col, 255)
    # premultiply (alpha is 0/255 so colour already premultiplied)
    return reveal, bands


def apply_wipe(old: np.ndarray, new: np.ndarray, p: float) -> np.ndarray:
    H, W = old.shape[:2]
    reveal, bands = wipe_masks(p, W, H)
    out = old.copy()
    m = reveal.astype(bool)
    out[m] = new[m]
    ba = bands[..., 3:4].astype(bool)[..., 0]
    out[ba] = bands[..., :3][ba]
    return out


def lip_open(rms: float, thresh: float = 0.08) -> int:
    """Mouth openness class from the vocal RMS envelope (spec §5.2 LipFlap): 0 closed, 1, 2."""
    if rms < thresh:
        return 0
    return 1 if rms < thresh * 2.4 else 2


def with_(p: Pose, **kw) -> Pose:
    return replace(p, **kw)
