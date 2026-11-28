"""Googly-eye + mouth rig (spec §1.4, §5.2 Blink/LookAt/LipFlap, §13.2 pupil physics, §13.3).

``EyeRig`` is *stateful and deterministic*: call ``step()`` once per frame in order. All
randomness (blink intervals, double-blink, wink, saccades) comes from an explicit seeded
Generator drawn **up front** in ``__init__`` so the schedule never depends on render order.

Coordinates inside the rig are *eye-radius units* (1.0 = eye white radius). Pupil physics:
    x'' = −k (x − target) − c x' − a_host
with k from 5 Hz, ζ = 0.30; a_host is the sprite's acceleration (landing → pupils bounce down then
settle; whip-exit → pupils lag behind). Pupils bounce off the inside of the white (restitution 0.45).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from engine.compose import imaging as I
from engine.compose.easing import ease_out_back, lerp, remap
from engine.compose.sprites import EyeBank

PUPIL_R = 0.45
MAX_OFF = 1.0 - PUPIL_R - 0.04
LOOK_MAX = 0.25                       # LookAt offset ≤ 0.25 eye radius (spec §5.2)
BLINK_CLOSE, BLINK_HOLD, BLINK_OPEN = 2, 1, 2
BLINK_LEN = BLINK_CLOSE + BLINK_HOLD + BLINK_OPEN


def blink_openness(k: int) -> float:
    """Lid openness (1 open … 0 closed) at frame ``k`` after a blink starts (spec: 2f/1f/2f)."""
    if k < 0 or k >= BLINK_LEN:
        return 1.0
    if k < BLINK_CLOSE:
        return 1.0 - (k + 1) / BLINK_CLOSE          # 0.5, 0.0
    if k < BLINK_CLOSE + BLINK_HOLD:
        return 0.0
    j = k - BLINK_CLOSE - BLINK_HOLD
    return (j + 1) / BLINK_OPEN                     # 0.5, 1.0


def plan_blinks(rng: np.random.Generator, n_frames: int, fps: int, start: int,
                blocked: list[tuple[int, int]]) -> list[int]:
    """Blink start frames: gaps ~ U(1.2 s, 3.2 s), 10 % double blink, none inside ``blocked``."""
    out: list[int] = []
    f = start + int(rng.uniform(1.2, 3.2) * fps)
    while f < n_frames:
        double = rng.random() < 0.10
        gap = int(rng.uniform(1.2, 3.2) * fps)
        if not any(a <= f <= b or a <= f + BLINK_LEN <= b for a, b in blocked):
            out.append(f)
            if double:
                out.append(f + BLINK_LEN + 1)
        f += gap + BLINK_LEN
    return out


@dataclass
class Pupil:
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0


@dataclass
class EyeState:
    """Everything the compositor needs for one frame."""
    pop: float = 1.0                  # FacePop scale (0 → 1.15 → 1)
    openness: float = 1.0
    wink_left: bool = False
    mouth: str = "smile"
    wide: float = 1.0                 # surprise: eyes scale
    pupils: tuple[tuple[float, float], tuple[float, float]] = ((0, 0), (0, 0))
    squash_x: float = 1.0             # turntable decal: horizontal squash (cos yaw)
    visible: bool = True


@dataclass
class EyeRig:
    bank: EyeBank
    eye_d: float                       # px, on-screen eye diameter at the host sprite's scale
    rng: np.random.Generator
    fps: int = 30
    n_frames: int = 240
    face_pop_start: int = 12           # frame the FacePop begins (landing + 2)
    blocked: list[tuple[int, int]] = field(default_factory=list)
    freq_hz: float = 5.0
    zeta: float = 0.30
    gain: float = 0.045                # host accel (px/frame²) → pupil force
    enabled: bool = True

    def __post_init__(self) -> None:
        self.blinks = plan_blinks(self.rng, self.n_frames, self.fps, self.face_pop_start + 20,
                                  self.blocked)
        wink_at = int(self.rng.uniform(0.35, 0.8) * self.n_frames)
        self.wink = (wink_at, wink_at + 9, bool(self.rng.integers(0, 2)))   # ≤ 1 per block
        self.saccade_every = int(self.fps * self.rng.uniform(0.9, 1.2))
        self._sacc_seed = int(self.rng.integers(0, 2**62))
        self._w = 2 * math.pi * self.freq_hz
        self._k = self._w**2
        self._c = 2 * self.zeta * self._w
        self.reset()

    def reset(self) -> None:
        """Back to frame 0 *without* redrawing the schedule (blinks/wink stay identical)."""
        self.p = [Pupil(), Pupil()]
        self.sacc = (0.0, 0.0)
        self.sacc_rng = np.random.Generator(np.random.PCG64(self._sacc_seed))
        self.look = (0.0, 0.0)           # smoothed LookAt offset
        self.last_frame = -1

    # ── physics ───────────────────────────────────────────────────────
    def step(self, frame: int, look_dir: tuple[float, float] | None,
             host_accel_px: tuple[float, float], surprised: bool = False,
             singing: int = 0, squash_x: float = 1.0, visible: bool = True) -> EyeState:
        """Advance one frame. ``look_dir`` = screen vector from the eyes to the target (px)."""
        assert frame == self.last_frame + 1 or self.last_frame < 0, "step frames in order"
        self.last_frame = frame
        dt = 1.0 / self.fps
        # LookAt: unit direction · LOOK_MAX, eased with lerp 0.2/frame
        if look_dir is not None:
            n = math.hypot(*look_dir)
            tgt = (look_dir[0] / n * LOOK_MAX, look_dir[1] / n * LOOK_MAX) if n > 1e-6 else (0, 0)
        else:
            tgt = (0.0, 0.0)
        if frame % self.saccade_every == 0:         # micro-saccade ≈ once per second
            self.sacc = (float(self.sacc_rng.uniform(-0.05, 0.05)),
                         float(self.sacc_rng.uniform(-0.04, 0.04)))
        goal = (tgt[0] + self.sacc[0], tgt[1] + self.sacc[1])
        self.look = (lerp(self.look[0], goal[0], 0.2), lerp(self.look[1], goal[1], 0.2))
        # host acceleration in eye-radius units / s²  (pseudo-force: pupils lag the host)
        r_px = self.eye_d / 2
        ax = host_accel_px[0] * self.fps**2 / r_px * self.gain
        ay = host_accel_px[1] * self.fps**2 / r_px * self.gain
        for i, pu in enumerate(self.p):
            for axis, a in (("x", ax), ("y", ay)):
                x, v = getattr(pu, axis), getattr(pu, "v" + axis)
                tgt_a = self.look[0 if axis == "x" else 1]
                for _ in range(4):                  # substeps keep the stiff spring stable
                    acc = -self._k * (x - tgt_a) - self._c * v - a
                    v += acc * dt / 4
                    x += v * dt / 4
                    lim = MAX_OFF
                    if abs(x) > lim:                # bounce off the inside of the white
                        x = math.copysign(lim, x)
                        v = -v * 0.45
                setattr(pu, axis, x)
                setattr(pu, "v" + axis, v)
            # keep inside the circular white, not just the square
            rr = math.hypot(pu.x, pu.y)
            if rr > MAX_OFF:
                pu.x, pu.y = pu.x * MAX_OFF / rr, pu.y * MAX_OFF / rr
                pu.vx *= 0.5
                pu.vy *= 0.5
        # lids: wake-up (closed 4 f then open), blinks, wink
        op = 1.0
        t = frame - self.face_pop_start
        if 0 <= t < 4:
            op = 0.0
        elif 4 <= t < 6:
            op = 0.5
        for b in self.blinks:
            if 0 <= frame - b < BLINK_LEN:
                op = min(op, blink_openness(frame - b))
        wink_l = False
        if self.wink[0] <= frame < self.wink[1] and op > 0.9:
            wink_l = self.wink[2]
            op = 1.0
        wide = 1.12 if surprised else 1.0
        mouth = "o" if surprised else ("smile", "open_small", "open_wide")[min(singing, 2)]
        # FacePop: 0 → 1.15 → 1 with easeOutBack over 6 frames (spec §5.2); overshoot s=2.3 → ×1.15
        pop = 0.0 if t < 0 else (ease_out_back(remap(t, 0, 6), 2.3) if t < 6 else 1.0)
        return EyeState(pop=pop, openness=op, wink_left=wink_l, mouth=mouth, wide=wide,
                        pupils=((self.p[0].x, self.p[0].y), (self.p[1].x, self.p[1].y)),
                        squash_x=squash_x, visible=visible and self.enabled)

    # ── drawing ───────────────────────────────────────────────────────
    def build(self, st: EyeState) -> tuple[np.ndarray, tuple[float, float]]:
        """Premultiplied RGBA rig image + anchor (eye-pair centre) in rig pixels."""
        d = self.eye_d
        bank = self.bank
        W, Hh = int(d * 2.5) + 2, int(d * 2.6) + 2
        ax, ay = W / 2, d * 0.75
        rig = np.zeros((Hh, W, 4), np.uint8)
        white = bank.sized("eye_white", d)
        pupil = bank.sized("pupil", d)
        wh, ww = white.shape[:2]
        clip = white[..., 3:4].astype(np.float32) / 255.0
        for side, sx in enumerate((-0.45, 0.45)):
            cx, cy = ax + sx * d, ay
            x0, y0 = int(round(cx - ww / 2)), int(round(cy - wh / 2))
            eye = white.copy()
            op = 0.0 if (st.wink_left and side == 0) else st.openness
            if op > 0.12:                                    # pupil (hidden when lids are shut)
                px = cx + st.pupils[side][0] * (d / 2)
                py = cy + st.pupils[side][1] * (d / 2)       # +y = down on screen
                M = I.affine((pupil.shape[1] / 2, pupil.shape[0] / 2), (px - x0, py - y0))
                tmp = cv2.warpAffine(pupil, M, (ww, wh), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                tmp = (tmp.astype(np.float32) * clip).astype(np.uint8)   # clip to the white
                I.over_rgba(eye, tmp)
            if op < 0.97:
                self._lid(eye, white, op)
            I.over_rgba(rig[y0:y0 + wh, x0:x0 + ww], eye)
        m = bank.sized(f"mouth_{st.mouth}", d, mouth=True)
        mh, mw = m.shape[:2]
        mx, my = int(round(ax - mw / 2)), int(round(ay + 1.05 * d - mh / 2))
        if mx >= 0 and mx + mw <= W and my >= 0 and my + mh <= Hh:
            I.over_rgba(rig[my:my + mh, mx:mx + mw], m)
        return rig, (ax, ay)

    def _lid(self, eye: np.ndarray, white: np.ndarray, op: float) -> None:
        """Upper lid: re-draw the white's own pixels above the lid line + a dark line."""
        h, w = white.shape[:2]
        cy = h / 2
        line_y = int(round(cy - (h / 2) * 0.92 * op)) if op > 0 else int(round(cy))
        line_y = min(max(line_y, 0), h - 1)
        top = white[:line_y]
        eye[:line_y] = top               # lid covers the pupil above the line
        if op <= 0.12:
            eye[line_y:] = white[line_y:]
        th = max(int(round(h * 0.055)), 2)
        y0 = max(line_y - th // 2, 0)
        y1 = min(y0 + th, h)
        chord = white[y0:y1, :, 3:4].astype(np.float32) / 255.0
        dark = np.array([22, 22, 26, 255], np.float32)
        seg = eye[y0:y1].astype(np.float32)
        seg = seg * (1 - chord) + dark * chord
        eye[y0:y1] = np.clip(seg, 0, 255).astype(np.uint8)

    def draw(self, canvas: np.ndarray, st: EyeState, M_host: np.ndarray,
             head: tuple[float, float]) -> None:
        """Draw the rig at ``head`` (host-sprite px) through the host's transform ``M_host``."""
        if not st.visible or st.pop <= 0.01:
            return
        rig, anchor = self.build(st)
        # rig → host sprite: translate so rig anchor lands on the head anchor, with pop/wide/squash
        s = st.pop * st.wide
        local = I.affine(anchor, head, sx=s * st.squash_x, sy=s)
        M = I.compose(M_host, local)
        I.draw(canvas, rig, M)
