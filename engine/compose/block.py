"""One letter block (spec §5.3). ``BlockScene.render(f)`` → RGB uint8 frame, pure in ``f``
(eye physics is re-simulated from frame 0 when frames are requested out of order).

Template, beats 0-indexed (bar = 4 beats):
  bar1  caption L1 · Upper DropIn @b0 · FacePop · Object enters @b2 · Sway · WhipExit @b3+9f
  bar2  caption L2 · Upper DropIn @b4 (x=.22W) · Lower DropIn @b5 (x=.76W) · ObjectPop @b6 (x=.50W)
  bar3  hold trio: Blink / LookAt / Sway / ObjectIdle; LipFlap on vocal; confetti at b8
  bar4  ShapeWipe @b12 → StockInsert b12..b16, hard cut on the downbeat
A 3-bar variant (Format B) drops bar 1's second half; a bars-parametrised ``Schedule`` handles both.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from engine.audio.sfx import SfxEvent
from engine.color import hex_to_hsv
from engine.compose import anim as A
from engine.compose import imaging as I  # noqa: N812
from engine.compose.eyes import EyeRig, EyeState
from engine.compose.sprites import EyeBank, LetterBank, ObjectBank, Sprite, TextBank
from engine.compose.stage import Background, Bokeh, Camera, Confetti, Layout, Sparkles
from engine.config import ROOT, sub_rng

EYE_D = 0.11            # eye diameter / cap height (spec §1.4)
OBJ_EYE = 0.18          # object eye diameter / object height


@dataclass(frozen=True)
class BeatClock:
    """Maps beat index → frame. Exact integers on the 120 BPM grid (15 f/beat); for a real song the
    local tempo is non-integer, so beats land on ``round(k · fpb)`` (never drifting)."""
    fps: int = 30
    frames_per_beat: float = 15.0

    def f(self, beat: float) -> int:
        return int(round(beat * self.frames_per_beat))

    @classmethod
    def from_bpm(cls, bpm: float, fps: int = 30) -> BeatClock:
        return cls(fps, fps * 60.0 / bpm)


@dataclass
class BlockSpec:
    letter: str
    word: str
    word_id: str
    font: str
    upper_color: str
    lower_color: str
    background: str
    caption_colors: tuple[str, str] = ("#d41a1a", "#6a15c8")
    object_entrance: str = "pop"           # pop | drop
    object_action: str = "hop"             # hop|sway|spin|walk_bob|wiggle|sparkle
    object_face: bool = True
    seed: int = 1
    bars: int = 4
    stock_path: str | None = None
    l1: str | None = None
    l2: str | None = None
    vocal_env: np.ndarray | None = None    # per-frame vocal RMS (0..2) for lip-flap
    object_h: float = 0.52
    # music-driven overrides (derived spec §14/§16): frames relative to the block's first frame
    sched: dict | None = None              # {'up2','low','obj2','confetti','cap2','wipe','cam'} -> local frame
    energy: np.ndarray | None = None       # 30 Hz energy over the block (index = local_time * 30)
    kicks: tuple = ()                      # local seconds of kick onsets  -> squash pulses
    snares: tuple = ()                     # local seconds of snare onsets -> bokeh pulses
    first_block: bool = False              # continues the intro's landing A: drop started 9 frames before frame 0
    bg_hue: float = 0.0                    # variety: colour rotation of the plate (degrees)
    object_hue: float = 0.0                # variety: colour rotation of the 3D object (degrees)

    def text1(self) -> str:
        return self.l1 or f"{self.letter} is for {self.word}"

    def text2(self) -> str:
        return self.l2 or f"{self.letter} {self.letter.lower()} {self.word}"


@dataclass
class Assets:
    """Per-video shared banks (loaded once; recoloured sprites cached across blocks)."""
    layout: Layout
    letters: LetterBank
    eyes: EyeBank
    captions: TextBank
    backgrounds: dict[str, Background] = field(default_factory=dict)
    objects: dict[str, ObjectBank] = field(default_factory=dict)

    @classmethod
    def create(cls, layout: Layout, caption_font: Path, budget_gb: float = 1.5) -> Assets:
        return cls(layout, LetterBank(layout.cap_px, budget_gb), EyeBank(),
                   TextBank(caption_font, int(round(layout.caption_size * layout.H))))

    def background(self, bg_id: str, hue: float = 0.0) -> Background:
        key = f"{bg_id}:{round(hue)}"
        if key not in self.backgrounds:
            if len(self.backgrounds) > 6:                      # many hues per run: keep memory flat
                self.backgrounds.pop(next(iter(self.backgrounds)))
            self.backgrounds[key] = Background.from_file(
                str(ROOT / f"assets/backgrounds/{bg_id}.png"), self.layout.W, self.layout.H, hue)
        return self.backgrounds[key]

    def obj(self, word_id: str, h_frac: float, hue: float = 0.0) -> ObjectBank:
        key = f"{word_id}:{h_frac}:{round(hue)}"
        if key not in self.objects:
            if len(self.objects) > 4:
                self.objects.pop(next(iter(self.objects)))
            self.objects[key] = ObjectBank(word_id, h_frac * self.layout.H, hue=hue)
        return self.objects[key]


class StockClip:
    """Sequential reader with cover-fit scaling to the output size."""

    def __init__(self, path: str, W: int, H: int):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(path)
        self.W, self.H = W, H
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.pos = 0
        self._last: np.ndarray | None = None

    def frame(self, k: int) -> np.ndarray:
        k %= self.n
        if k != self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            self.pos = k
        ok, im = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, im = self.cap.read()
            self.pos = 0
        self.pos += 1
        h, w = im.shape[:2]
        s = max(self.W / w, self.H / h)
        im = cv2.resize(im, (int(math.ceil(w * s)), int(math.ceil(h * s))), interpolation=cv2.INTER_AREA)
        y0, x0 = (im.shape[0] - self.H) // 2, (im.shape[1] - self.W) // 2
        self._last = np.ascontiguousarray(im[y0:y0 + self.H, x0:x0 + self.W, ::-1])
        return self._last


@dataclass
class Inst:
    """One animated thing on stage."""
    name: str
    kind: str                                   # letter | object
    sprite: object                              # callable(f) -> Sprite
    pose: object                                # callable(f) -> Pose | None
    rig: EyeRig | None
    sway_phase: int = 0


class BlockScene:
    def __init__(self, spec: BlockSpec, assets: Assets, clock: BeatClock, n_frames: int | None = None,
                 stock: StockClip | None = None):
        self.s, self.a, self.clock = spec, assets, clock
        self.L = assets.layout
        self.W, self.H = self.L.W, self.L.H
        self.fps = clock.fps
        bf = self.bf = clock.f
        self.N = n_frames or bf(4 * spec.bars)
        self.bg = assets.background(spec.background, spec.bg_hue)
        self.stock = stock
        rng = sub_rng(spec.seed, "block", spec.word_id)
        self.rng_particles = sub_rng(spec.seed, "particles")
        # ── schedule (frames) ──
        NEVER = 10**7                        # phase-1 actors do not exist in compact templates
        if spec.bars >= 4:                   # spec §5.3: 4 bars (8 s @120 BPM)
            self.t_up1, self.t_obj1, self.t_whip = bf(0), bf(2), bf(3) + 9
            self.t_up2, self.t_low, self.t_obj2 = bf(4), bf(5) + 2, bf(6)   # +2 f: no two letters together
            self.t_confetti, self.t_cam, self.t_wipe, self.t_cap2 = bf(8), bf(8), bf(12), bf(4)
        else:                                # compact templates: 2 bars (song) / 3 (fmt B)
            self.t_up1 = self.t_obj1 = self.t_whip = NEVER
            self.t_up2, self.t_low, self.t_obj2 = bf(0), bf(1) + 2, bf(2)
            self.t_confetti, self.t_cap2 = bf(4), bf(4)
            self.t_cam = bf(4)
            self.t_wipe = bf(6) if spec.bars == 2 else bf(8)
        if spec.sched:                       # real beat / sung-word times from the music map
            for k, v in spec.sched.items():
                setattr(self, "t_" + k, int(v))
        self.t_cap_end = self.t_wipe
        self.wipe_frames = A.WIPE_FRAMES
        self.kick_frames = np.array([int(round(t * clock.fps)) for t in spec.kicks], dtype=np.int64)
        self.snare_frames = np.array([int(round(t * clock.fps)) for t in spec.snares], dtype=np.int64)
        self.camera_signs = (1.0 if rng.random() < 0.5 else -1.0, 1.0 if rng.random() < 0.5 else -1.0)
        # ── geometry ──
        self.up = {"font": spec.font, "glyph": spec.letter.upper()}
        self.lo = {"font": spec.font, "glyph": spec.letter.lower()}
        self.objb = assets.obj(spec.word_id, spec.object_h, spec.object_hue)
        self.eye_d = EYE_D * self.L.cap_px
        env = spec.vocal_env
        self.env = env if env is not None else np.zeros(self.N + 8)
        self._build_instances(rng)
        self.bokeh = Bokeh.make(sub_rng(spec.seed, "bokeh"), self.W, self.H)
        confetti_colors = [I.hex_rgb(c) for c in (spec.upper_color, spec.lower_color,
                                                  spec.caption_colors[0], spec.caption_colors[1],
                                                  "#ffd400", "#00c8dc")]
        self.confetti = Confetti.make(self.rng_particles, self.t_confetti,
                                      (self.L.x(self.L.p2_object_x), 0.60 * self.H), self.H,
                                      confetti_colors)
        self.sparkles: Sparkles | None = None
        if spec.object_action == "sparkle":
            self.sparkles = Sparkles.make(self.rng_particles,
                                          (self.L.x(self.L.p2_object_x), 0.52 * self.H),
                                          0.2 * self.H, self.t_obj2 + 10, self.t_wipe)
        self.vig = I.vignette_mask(self.W, self.H, 0.10)
        self._shadow_cache: dict = {}
        self._refl_cache: dict = {}
        self._pose_cache: dict = {}

    # ───────────────────────── music-driven intensity ─────────────────────────
    def e_at(self, f: int) -> float:
        """Energy 0..~1.3 at local frame f (30 Hz envelope); 0.6 when no music map is attached."""
        e = self.s.energy
        if e is None or len(e) == 0:
            return 0.6
        i = int(np.clip(f * 30 // self.fps, 0, len(e) - 1))
        return float(e[i])

    def kick_pulse(self, f: int) -> float:
        """1 on a kick onset, decaying over ~8 frames (squash pulse)."""
        if len(self.kick_frames) == 0:
            return 0.0
        d = f - self.kick_frames
        d = d[(d >= 0) & (d < 10)]
        return float(np.exp(-d.min() / 3.0)) if len(d) else 0.0

    def snare_pulse(self, f: int) -> float:
        if len(self.snare_frames) == 0:
            return 0.0
        d = f - self.snare_frames
        d = d[(d >= 0) & (d < 8)]
        return float(np.exp(-d.min() / 2.5)) if len(d) else 0.0

    # ───────────────────────── instances ─────────────────────────
    def _letter_pose_fn(self, f0: int, xfrac: float, phase: int, whip: int | None,
                        impact: float = 1.0):
        L = self.L
        fpb = self.clock.frames_per_beat

        def pose(f: int):
            p = A.drop_in(f, f0, L.x(xfrac), L.floor_y, self.H, impact=impact)
            if p is None:
                return None
            land = A.land_frame(f0)
            if f >= land + 8:                                   # sway + bob after settling
                ramp = min((f - land - 8) / 10.0, 1.0)
                rot, dy = A.sway(f, land + 8, fpb, phase, self.H, amp_deg=3.0 * (0.8 + 0.5 * self.e_at(f)))
                kp = self.kick_pulse(f)
                p = replace(p, rot=p.rot + rot * ramp, y=p.y + dy * ramp, height=max(-dy * ramp, 0.0),
                            sx=p.sx * (1 + 0.05 * kp), sy=p.sy * (1 - 0.07 * kp))
            if whip is not None:
                sx, sy = A.anticipation(f, whip)
                dx, blur = A.whip_dx(f, whip, self.W)
                if f > whip + A.WHIP_FRAMES:
                    return None
                p = replace(p, sx=p.sx * sx, sy=p.sy * sy, x=p.x + dx, blur_x=blur)
            return p
        return pose

    def _object_pose_fn(self, f_in: int, xfrac: float, whip: int | None, entrance: str):
        L = self.L
        fpb = self.clock.frames_per_beat
        action = self.s.object_action

        def pose(f: int):
            if f < f_in:
                return None
            x, y = L.x(xfrac), L.floor_y
            if entrance == "drop":
                p = A.drop_in(f, f_in, x + 0.12 * self.W, y, self.H, fall=11, impact=0.7)
                if p is None:
                    return None
                p = replace(p, x=x + 0.12 * self.W * (1 - A.E.ease_out_quad(
                    min((f - f_in) / 11.0, 1.0))))
                settled = f_in + 11 + 10
            else:
                s = A.pop_scale(f - f_in)
                p = A.Pose(x, y, sx=s, sy=s, airborne=False, landing=(f == f_in + 4))
                settled = f_in + 10
            if f >= settled:
                ramp = min((f - settled) / 6.0, 1.0)
                if action in ("hop", "walk_bob"):
                    per = int(round(2 * fpb))
                    amp = (0.07 if action == "hop" else 0.02) * self.H * (0.7 + 0.6 * self.e_at(f))
                    dy, sx, sy, lean = A.hop(f, settled, per, amp)
                    p = replace(p, y=p.y + dy * ramp, sx=p.sx * (1 + (sx - 1) * ramp),
                                sy=p.sy * (1 + (sy - 1) * ramp), rot=p.rot + lean * ramp,
                                height=max(-dy, 0.0) * ramp, airborne=dy < -1.0)
                elif action == "wiggle":
                    p = replace(p, rot=p.rot + 6.0 * math.sin((f - settled) / fpb * math.tau * 0.5) * ramp)
                else:   # sway / spin / sparkle: gentle sway, turntable handles spin
                    rot, dy = A.sway(f, settled, fpb, 1, self.H, amp_deg=4.0, bob=0.010)
                    p = replace(p, rot=p.rot + rot * ramp, y=p.y + dy * ramp,
                                height=max(-dy * ramp, 0.0))
            if whip is not None:
                sx, sy = A.anticipation(f, whip)
                dx, blur = A.whip_dx(f, whip, self.W)
                if f > whip + A.WHIP_FRAMES:
                    return None
                p = replace(p, sx=p.sx * sx, sy=p.sy * sy, x=p.x + dx, blur_x=blur)
            return p
        return pose

    def _turntable_index(self, f: int, f_start: int) -> int:
        """Which pre-rendered turntable frame: spin = full rotation per 2 bars; else gentle look
        around (±35°) so the toy turns toward the letters and back."""
        n, fpb = self.objb.n, self.clock.frames_per_beat
        u = f - f_start
        if self.s.object_action == "spin":
            return int((u / (8 * fpb)) * n) % n
        yaw = 35.0 * math.sin(max(u, 0) / (4 * fpb) * math.tau) * (1 if u > 16 else 0)
        return int(round(yaw / 15.0)) % n

    def _build_instances(self, rng: np.random.Generator) -> None:
        sp, a, bank = self.s, self.a, self.a.letters
        fps = self.fps
        blockers = lambda f0: [(f0, f0 + 12)]  # noqa: E731 — no blinking during drops
        sprite_up = lambda f: bank.get(sp.font, sp.letter.upper(), sp.upper_color)  # noqa: E731
        sprite_lo = lambda f: bank.get(sp.font, sp.letter.lower(), sp.lower_color)  # noqa: E731
        up1 = Inst("up1", "letter", sprite_up,
                   self._letter_pose_fn(self.t_up1, self.L.p1_upper_x, 0, self.t_whip), None)
        up2 = Inst("up2", "letter", sprite_up,
                   self._letter_pose_fn(self.t_up2, self.L.p2_upper_x, 0, None), None, 0)
        lo = Inst("lo", "letter", sprite_lo,
                  self._letter_pose_fn(self.t_low, self.L.p2_lower_x, 1, None), None, 1)
        entrance = sp.object_entrance
        o1 = Inst("obj1", "object",
                  lambda f: self.objb.frame(self._turntable_index(f, self.t_obj1)),
                  self._object_pose_fn(self.t_obj1, self.L.p1_object_x, self.t_whip, entrance), None)
        o2 = Inst("obj2", "object",
                  lambda f: self.objb.frame(self._turntable_index(f, self.t_obj2)),
                  self._object_pose_fn(self.t_obj2, self.L.p2_object_x, None, "pop"), None)
        for inst, f0 in ((up1, self.t_up1), (up2, self.t_up2), (lo, self.t_low)):
            inst.rig = EyeRig(a.eyes, self.eye_d, sub_rng(sp.seed, "eyes", inst.name), fps,
                              self.N, face_pop_start=A.land_frame(f0) + 2, blocked=blockers(f0))
        for inst, f0 in ((o1, self.t_obj1), (o2, self.t_obj2)):
            if sp.object_face:
                inst.rig = EyeRig(a.eyes, OBJ_EYE * sp.object_h * self.H,
                                  sub_rng(sp.seed, "eyes", inst.name), fps, self.N,
                                  face_pop_start=f0 + 8, blocked=[(f0, f0 + 20)])
        self.insts = [up1, o1, up2, lo, o2]
        self.by_name = {i.name: i for i in self.insts}

    # ───────────────────────── per-frame state ─────────────────────────
    def pose(self, inst: Inst, f: int):
        k = (inst.name, f)
        if k not in self._pose_cache:
            if len(self._pose_cache) > 4096:
                self._pose_cache.clear()
            self._pose_cache[k] = inst.pose(f)
        return self._pose_cache[k]

    def camera(self, f: int) -> Camera:
        cam = Camera(self.W, self.H, zoom=A.push_in(f, self.N))
        sx = sy = 0.0
        for f_land, heavy in self._landings():
            dx, dy = A.shake_offset(f, f_land, self.camera_signs, amp=3.0 if heavy else 1.5)
            sx += dx
            sy += dy
        cam.shake = (sx * self.W / 1920, sy * self.H / 1080)
        return cam

    def _landings(self) -> list[tuple[int, bool]]:
        return [(A.land_frame(t), True) for t in (self.t_up1, self.t_up2, self.t_low) if t < self.N]

    def _head_screen(self, inst: Inst, f: int, cam: Camera) -> tuple[float, float] | None:
        p = self.pose(inst, f)
        if p is None:
            return None
        sp = inst.sprite(f)
        cx = p.x
        cy = p.y - sp.cap_px * 0.5 * p.sy
        return cam.pt(cx, cy)

    def _eye_state(self, inst: Inst, f: int) -> EyeState | None:
        """Advance ``inst.rig`` to frame ``f`` (re-simulating from the start if needed)."""
        rig = inst.rig
        if rig is None:
            return None
        if rig.last_frame >= f:
            rig.reset()                              # random access: re-simulate from frame 0
        st = None
        for g in range(rig.last_frame + 1, f + 1):
            st = self._step_rig(inst, g)
        return st

    def _step_rig(self, inst: Inst, g: int) -> EyeState:
        rig = inst.rig
        p0, p1, p2 = self.pose(inst, g), self.pose(inst, g - 1), self.pose(inst, g - 2)
        if p0 is None:
            return rig.step(g, None, (0, 0), visible=False)
        ax = ay = 0.0
        if p1 is not None and p2 is not None:
            ax = p0.x - 2 * p1.x + p2.x
            ay = p0.y - 2 * p1.y + p2.y
        # LookAt: letters watch the object; the object looks at the camera; everyone looks at the
        # camera on the downbeat of bar 3 (spec §13.3)
        look = None
        b8 = self.t_cam
        if inst.kind == "letter" and not (b8 <= g < b8 + 12):
            tgt = self.by_name["obj2" if g >= self.t_up2 else "obj1"]
            tp = self.pose(tgt, g)
            if tp is not None:
                tsp = tgt.sprite(g)
                look = (tp.x - p0.x, (tp.y - tsp.cap_px * 0.5) - (p0.y - self.L.cap_px * 0.9))
                if abs(look[0]) + abs(look[1]) < 1e-3:
                    look = None
        surprised = inst.kind == "letter" and self.t_obj2 <= g < self.t_obj2 + 10
        singing = 0
        if self._sings(inst, g):
            from engine.compose.anim import lip_open
            singing = lip_open(float(self.env[min(g, len(self.env) - 1)]))
        squash_x, visible = 1.0, True
        if inst.kind == "object":
            idx = self._turntable_index(g, self.t_obj1 if inst.name == "obj1" else self.t_obj2)
            yaw = math.radians(self.objb.face(idx)[0])
            squash_x = max(math.cos(yaw), 0.05)
            visible = math.cos(yaw) > 0.25
        return rig.step(g, look, (ax, ay), surprised=surprised, singing=singing,
                        squash_x=squash_x, visible=visible)

    def _sings(self, inst: Inst, f: int) -> bool:
        if inst.name == "up1":
            return f < self.t_whip
        if inst.name == "up2":
            return self.t_up2 <= f < self.t_wipe
        if inst.name == "lo":
            return self.t_low <= f < self.t_wipe
        if inst.name == "obj2":
            return self.t_obj2 <= f < self.t_wipe
        return False

    # ───────────────────────── drawing ─────────────────────────
    def _shadow(self, sp: Sprite, key):
        if key not in self._shadow_cache:
            self._shadow_cache[key] = I.contact_shadow(sp.img, origin_y=sp.origin[1])
        return self._shadow_cache[key]

    def _glow(self, shadow: np.ndarray, name: str) -> np.ndarray:
        key = ("glow", name)
        if key not in self._shadow_cache:
            hexc = self.s.lower_color if name == "lo" else self.s.upper_color
            rgb = np.array(I.hex_rgb(hexc), np.float32)
            a = shadow[..., 3].astype(np.float32) / 255.0
            g = np.zeros(shadow.shape, np.uint8)
            g[..., :3] = np.clip(rgb * a[..., None] * 0.9, 0, 255).astype(np.uint8)
            g[..., 3] = (a * 140).astype(np.uint8)
            self._shadow_cache[key] = g
        return self._shadow_cache[key]

    def _refl(self, sp: Sprite, key):
        if key not in self._refl_cache:
            self._refl_cache[key] = I.reflection_sprite(sp.img, 1.5)
        return self._refl_cache[key]

    def stage_frame(self, f: int) -> np.ndarray:
        cam = self.camera(f)
        canvas = self.bg.frame(cam, drift_px=-0.35 * f)
        self.bokeh.draw(canvas, f, self.fps, self.clock.frames_per_beat, cam, boost=1.0 + 0.9 * self.snare_pulse(f))
        Mc = cam.matrix()
        floor_s = cam.pt(0, self.L.floor_y)[1]
        draw_list = []
        for inst in self.insts:
            p = self.pose(inst, f)
            if p is None or (inst.kind == "object" and p.sx < 0.02):
                continue
            sp = inst.sprite(f)
            M0 = I.affine(sp.origin, (p.x, p.y), p.sx, p.sy, p.rot)
            M = I.compose(Mc, M0)
            draw_list.append((inst, p, sp, M))
        # shadows (opacity falls with height)
        for inst, p, sp, M in draw_list:
            sh, ay = self._shadow(sp, (inst.name, id(sp.img)))
            h = min(max(p.height, 0.0) / (0.30 * self.H), 1.0)
            fade = 1.0 - A.E.smoothstep(h)                 # fully gone when high above the floor
            M0 = I.affine((sh.shape[1] / 2, ay), (p.x, self.L.floor_y + 0.002 * self.H),
                          p.sx * (1 - 0.30 * h), 1.0 - 0.3 * h)
            I.draw(canvas, sh, I.compose(Mc, M0), opacity=fade)
            if inst.kind == "letter":                       # soft colour bleed on the glossy floor
                gl = self._glow(sh, inst.name)
                I.draw(canvas, gl, I.compose(Mc, M0.copy()), opacity=0.55 * fade)
        # reflections: mirror about the floor line, 25 % opacity, vertical fade
        for inst, p, sp, M in draw_list:
            if p.y < -0.2 * self.H:
                continue
            rf = self._refl(sp, (inst.name, id(sp.img), "r"))
            F = np.array([[1, 0, 0], [0, -1, 2 * floor_s]], np.float64)   # mirror about the floor
            I.draw(canvas, rf, I.compose(F, M), opacity=0.30,
                   fade=(floor_s, 0.46 * self.L.cap_px * cam.zoom))
        # sprites
        for inst, p, sp, M in draw_list:
            I.draw(canvas, sp.img, M, blur_x=p.blur_x)
        # eyes (always on top: never covered by another sprite, spec §13.7)
        for inst, p, sp, M in draw_list:
            st = self._eye_state(inst, f)
            if st is not None and sp.head is not None:
                inst.rig.draw(canvas, st, M, sp.head)
        # particles
        self.confetti.draw(canvas, f, cam, self.H)
        if self.sparkles:
            self.sparkles.draw(canvas, f, cam, self.H)
        self._caption(canvas, f)
        I.apply_bloom(canvas, 244, 0.07 + 0.07 * self.e_at(f))
        I.apply_vignette(canvas, self.vig)
        return canvas

    def _caption(self, canvas: np.ndarray, f: int) -> None:
        if f >= self.t_cap_end:
            return
        text = self.s.text1() if f < self.t_cap2 else self.s.text2()
        k0 = 0 if f < self.t_cap2 else self.t_cap2
        c1, c2 = A.shimmer_pair(f, k0, self.clock.frames_per_beat, *self.s.caption_colors)
        toks = text.split(" ")
        if text == self.s.text1() and len(toks) >= 3:
            parts = [(toks[0], I.hex_rgb(c1)), (" ".join(toks[1:]), I.hex_rgb(c2))]
        else:
            parts = [(" ".join(toks[:-1]), I.hex_rgb(c1)), (toks[-1], I.hex_rgb(c2))]
        sp = self.a.captions.render(parts)
        M = I.affine(sp.origin, (self.W / 2, self.L.caption_base * self.H))
        I.draw(canvas, sp.img, M)

    # ───────────────────────── top level ─────────────────────────
    def stock_frame(self, f: int) -> np.ndarray | None:
        if self.stock is None:
            return None
        k = f - self.t_wipe
        n_stock = max(self.N - self.t_wipe, 1)
        im = self.stock.frame(k)
        z = 1.0 + 0.06 * (k / n_stock)                          # Ken Burns 1.00 → 1.06
        if z > 1.0005:
            M = np.array([[z, 0, self.W / 2 * (1 - z)], [0, z, self.H / 2 * (1 - z)]], np.float64)
            im = cv2.warpAffine(im, M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        return im

    def render(self, f: int) -> np.ndarray:
        if f < self.t_wipe:
            return self.stage_frame(f)
        stock = self.stock_frame(f)
        if f < self.t_wipe + self.wipe_frames:
            old = self.stage_frame(min(f, self.t_wipe - 1)) if stock is not None else self.stage_frame(f)
            new = stock if stock is not None else old
            return A.apply_wipe(old, new, (f - self.t_wipe + 1) / self.wipe_frames)
        return stock if stock is not None else self.stage_frame(min(f, self.t_wipe + self.wipe_frames))

    # ───────────────────────── audio schedule ─────────────────────────
    def sfx_events(self) -> list[SfxEvent]:
        fps = self.fps
        ev: list[SfxEvent] = []
        # (a) every drop-in: whoosh at release, boing on the landing frame (lowercase = higher pitch)
        for f0, semi in ((self.t_up1, 0), (self.t_up2, 0), (self.t_low, 4)):
            if f0 >= self.N:
                continue
            ev.append(SfxEvent(f0 / fps, "whoosh", 0.7))
            ev.append(SfxEvent(A.land_frame(f0) / fps, "boing", 1.0, semi))
        # (b) object pops
        for f0 in (self.t_obj1, self.t_obj2):
            if f0 < self.N:
                ev.append(SfxEvent((f0 + 2) / fps, "pop", 0.9))
        if self.t_whip < self.N:
            ev.append(SfxEvent(self.t_whip / fps, "whoosh", 0.8))  # the whip reset
        ev.append(SfxEvent(self.t_confetti / fps, "confetti", 0.7))
        ev.append(SfxEvent(self.t_wipe / fps, "wipe", 0.8))
        ev.append(SfxEvent((self.t_wipe + 2) / fps, "sparkle", 0.6))
        # (c) object hop landings (soft)
        fpb = self.clock.frames_per_beat
        if self.s.object_action in ("hop", "walk_bob"):
            per = int(round(2 * fpb))
            for k, f0 in enumerate(range(self.t_obj2 + 10, self.t_wipe, per)):
                ev.append(SfxEvent((f0 + per - 2) / fps, "boing", 0.35, 7))
        # (d) tiny blips on the main letter's blinks
        for name in ("up1", "up2"):
            rig = self.by_name[name].rig
            if rig:
                for b in rig.blinks:
                    ev.append(SfxEvent(b / fps, "blip", 0.10))
        return ev

    def duck_spans(self, l1: tuple[float, float] | None) -> list[tuple[float, float]]:
        return [l1] if l1 else []


def contrast_ok(letter_hex: str, bg_hex: str, dmin: float = 25.0) -> bool:
    from engine.color import delta_e_hex
    return delta_e_hex(letter_hex, bg_hex) >= dmin and hex_to_hsv(letter_hex)[1] >= 0.5
