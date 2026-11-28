"""Show scenes (derived spec §15.3-15.5): Troupe (kids + dancing letters), IntroScene (4 variants),
ChorusScene, OutroScene. All timing comes from the BeatMap — no fixed grid; frame = round(t*fps).
Each scene is a pure function of absolute time ``t`` (eye physics re-simulated on random access).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from engine.audio.sfx import SfxEvent
from engine.audio.voice import Line, pick_line
from engine.compose import anim as A
from engine.compose import dance as D
from engine.compose import imaging as I  # noqa: N812
from engine.compose import subscribe as SUB
from engine.compose.cast import KidSpec
from engine.compose.danceset import DanceStage
from engine.compose.easing import ease_in_cubic, ease_in_quad, ease_out_quad, smoothstep
from engine.compose.eyes import EyeRig
from engine.compose.kidrender import LetterLimbs, letter_attach
from engine.compose.sprites import EyeBank, LetterBank, TextBank
from engine.compose.stage import Background, Bokeh, Camera, Confetti, Sparkles
from engine.config import ROOT, sub_rng
from engine.music.analysis import MusicMap

VARIANTS = ("run_in", "spotlight", "parade", "circle")
PALETTE = ["#e01b1b", "#22d622", "#3030e8", "#e01b9a", "#ff6a00", "#8a25e0"]      # fallback only


def palette_for(seed: int) -> list[str]:
    """This scene family's colours: generated from the seed, so every video has its own (see make/variety.py)."""
    from engine.make import variety
    return variety.run_palette(sub_rng(seed, "palette"))
FPS = 30
WHIP_F = A.WHIP_FRAMES


# ───────────────────────── dancing letter ─────────────────────────
class LetterDancer:
    def __init__(self, glyph: str, color: str, font: str, bank: LetterBank, eyes: EyeBank, rng, n_frames: int,
                 bu_px: float):
        self.glyph, self.color, self.font, self.bank, self.bu = glyph, color, font, bank, bu_px
        sp = bank.get(font, glyph, color)
        self.limbs = LetterLimbs(sp.cap_px)
        self.attach = letter_attach(sp.img, sp.origin, sp.cap_px)
        self.rig = EyeRig(eyes, 0.11 * sp.cap_px, rng, FPS, n_frames, face_pop_start=-1000)
        self.f_origin = 0

    def eye_state(self, f: int, accel_fn, singing: int = 0):
        rig = self.rig
        if rig.last_frame >= f:
            rig.reset()
        st = None
        for g in range(max(rig.last_frame + 1, self.f_origin), f + 1):
            ax, ay = accel_fn(g)
            st = rig.step(g, None, (ax, ay), singing=singing)
        return st

    def draw(self, canvas, pose: D.Pose, x: float, floor_y: float, st, scale: float = 1.0, drop: A.Pose | None = None,
             opacity: float = 1.0) -> None:
        sp = self.bank.get(self.font, self.glyph, self.color)
        dy = pose.dy * self.bu
        sx, sy, rot = (1 + 0.09 * pose.squash) * scale, (1 - 0.13 * pose.squash) * scale, pose.torso * 0.7
        if drop is not None:
            dy, rot, sx, sy = drop.y - floor_y, drop.rot, sx * drop.sx, sy * drop.sy
        M = I.affine(sp.origin, (x, floor_y + dy), sx, sy, rot)
        self.limbs.draw_back(canvas, M, self.attach, pose)
        I.draw(canvas, sp.img, M, opacity=opacity)
        self.limbs.draw_front(canvas, M, self.attach, pose)
        if st is not None and sp.head is not None:
            self.rig.draw(canvas, st, M, sp.head)


# ───────────────────────── troupe = kids + letters ─────────────────────────
class Troupe:
    def __init__(self, mm: MusicMap, cast: list[KidSpec], glyphs: list[str], W: int, H: int, seed: int,
                 eyes: EyeBank, t_plan: tuple[float, float], n_frames: int = 10**5, font: str = "nunito",
                 letter_cap: float = 0.24, formation_every_bars: int = 2, kid_formations=D.PLAN_FORMATIONS,
                 forced_moves: tuple[str, ...] | None = None, forced_after: float = -1.0):
        self.mm, self.bm, self.W, self.H = mm, mm.beatmap, W, H
        self.eyes = eyes
        rng = sub_rng(seed, "troupe")
        ph = D.plan_choreography(rng, len(cast), self.bm, t_plan[0], t_plan[1], mm.energy_at,
                                 formation_every_bars=formation_every_bars, formations=kid_formations)
        if forced_moves:
            ph = [D.Phrase(p.t0, p.t1, p.beat0, p.beat1, tuple(forced_moves[(i + j) % len(forced_moves)]
                                                                for j in range(len(cast))), p.offsets, p.formation,
                           p.unison, p.energy) if p.t0 >= forced_after else p for i, p in enumerate(ph)]
        self.kids = DanceStage(cast, ph, mm, W, H, eyes, seed, n_frames=n_frames)
        self.kids.f_origin = max(int(round(t_plan[0] * FPS)) - 2, 0)
        self.letter_bank = LetterBank(letter_cap * H)
        self.bu = self.kids._bu
        self.pal = palette_for(seed)
        self.letters = [LetterDancer(g, self.pal[i % len(self.pal)], font, self.letter_bank, eyes,
                                     sub_rng(seed, "letter", i, g), n_frames, self.bu)
                        for i, g in enumerate(glyphs)]
        self.phr_letters = D.plan_choreography(sub_rng(seed, "lchoreo"), max(len(glyphs), 1), self.bm, t_plan[0],
                                               t_plan[1], mm.energy_at, formation_every_bars=1000,
                                               formations=("line",)) if glyphs else []
        for L in self.letters:
            L.f_origin = self.kids.f_origin
        # letters dance in a BACK row (evenly spaced, higher on the stage); the kids dance in front of them
        self.letter_x = list(np.linspace(0.16, 0.84, max(len(glyphs), 1)) * W)
        self.letter_floor = 0.535 * H
        self.letter_enter: list[float | None] = [None] * len(glyphs)

    def draw_letters(self, canvas, t: float, global_dx: float = 0.0, freeze: tuple[float, float] | None = None,
                     scale_pop: float = 1.0) -> None:
        f = int(round(t * FPS))
        for i, L in enumerate(self.letters):
            te = self.letter_enter[i]
            if te is None or t < te - 1e-9:
                continue
            x = self.letter_x[i] + global_dx
            pose = D.pose_at(self.phr_letters, i, self.bm, t, self.kids.amp(t)) if self.phr_letters else D.Pose()
            if freeze and freeze[0] <= t < freeze[1]:
                w = min((t - freeze[0]) / 0.2, 1.0)
                pose = D.lerp_pose(pose, D.FREEZE_POSES[i % 4], smoothstep(w))
            f0 = int(round(te * FPS))
            dp = A.drop_in(f, f0, x, self.letter_floor, self.H)
            drop = dp if (dp is not None and f < f0 + 9 + 8) else None

            def accel(g, i=i, x=x):
                tt = g / FPS
                p0 = D.pose_at(self.phr_letters, i, self.bm, tt, 0.8).dy if self.phr_letters else 0.0
                p1 = D.pose_at(self.phr_letters, i, self.bm, tt - 1 / FPS, 0.8).dy if self.phr_letters else 0.0
                p2 = D.pose_at(self.phr_letters, i, self.bm, tt - 2 / FPS, 0.8).dy if self.phr_letters else 0.0
                return 0.0, (p0 - 2 * p1 + p2) * self.bu

            st = L.eye_state(f, accel, self.mm.sing_level(t))
            L.draw(canvas, pose, x, self.letter_floor, st, scale_pop, drop)


def kid_schedule(variant: str, k: int, compact: bool) -> tuple[int, float]:
    """(start beat, duration beats) of kid k's entrance. Starts and ARRIVALS are whole beats (events on the beat)."""
    sb = k // 2 if compact else k
    dur = {"run_in": 1.0 if compact else 2.0, "parade": 2.0 if compact else 3.0, "circle": 1.0}.get(variant, 0.0)
    return sb, dur


LETTER_BEATS = (4, 5, 6, 7)
LETTER_BEATS_COMPACT = (1, 2, 3, 5)
DROP_F = 9


# ───────────────────────── intro plan ─────────────────────────
@dataclass
class IntroPlan:
    variant: str
    bars: int
    t0: float                      # downbeat where the intro window starts
    T1: float                      # downbeat where letter block 1 starts (the intro ends here)
    bar_t: list[float]             # B+1 downbeat times (t0 … T1)
    voice_bar: int
    voice_t: float
    title_t: float
    freeze_t: float
    whip_t0: float
    a_drop_t0: float
    line: Line
    glyphs: str = "ABCD"


def plan_intro(rng: np.random.Generator, mm: MusicMap, bar_seconds_fallback: float = 2.0, variant: str | None = None,
               log=print) -> IntroPlan:
    bm = mm.beatmap
    first_sung = min((b.start_s for b in mm.blocks if b.pass_index == 0), default=None)
    # bar starts incl. those before the first detected downbeat (the BeatMap extrapolates the tempo backwards)
    ext = np.array([float(bm.bar_time(k)) for k in range(-16, len(bm.bar_starts))])
    bars = ext[ext >= 0.0]
    if first_sung is None:                                    # lyric-free: 4 bars after the song's own lead-in
        first_sung = float(bars[min(4, len(bars) - 1)])
        log("warning: no sung words -> intro ends on the 5th downbeat")
    cand = bars[bars <= first_sung + 0.12]
    T1 = float(cand[-1]) if len(cand) else float(bars[0])
    iT = int(np.argmin(np.abs(bars - T1)))
    avail = iT                                                # bars that fit before T1 (from t>=0)
    B = 4 if avail >= 4 else 2 if avail >= 2 else max(avail, 1)
    if avail < 1:
        log("warning: first letter starts almost immediately -> 1-bar intro")
        t_first = float(bm.time_of_beat(bm.downbeat_phase - 4))
        bar_t = [max(0.0, t_first), T1]
        B = 1
    else:
        bar_t = [float(bars[iT - B + k]) for k in range(B + 1)]
    v = variant if variant in VARIANTS else VARIANTS[int(rng.integers(0, len(VARIANTS)))]
    vb = B - 2 if B >= 3 else 0
    bar_dur = bar_t[vb + 1] - bar_t[vb]
    line = pick_line(rng, "intro", bar_dur, log=log)
    whip = T1 - WHIP_F / FPS
    raw = bar_t[vb] + line.last_word_frac * bar_dur
    cand_b = bm.beats[(bm.beats > bar_t[vb]) & (bm.beats < whip - 0.15)]
    freeze = float(cand_b[np.argmin(np.abs(cand_b - raw))]) if len(cand_b) else min(raw, whip - 0.15)   # on a beat
    return IntroPlan(v, B, bar_t[0], T1, bar_t, vb, bar_t[vb], bar_t[vb], freeze, whip, T1 - 9 / FPS, line)


# ───────────────────────── scene base ─────────────────────────
class _Scene:
    def __init__(self, mm: MusicMap, W: int, H: int, bg_id: str, seed: int, hue: float | None = None):
        self.mm, self.bm, self.W, self.H, self.seed = mm, mm.beatmap, W, H, seed
        if hue is None:                                      # chorus / outro: a random plate colour per video
            from engine.make import variety
            hue = variety.plate_hue(sub_rng(seed, "plate"))
        self.bg = Background.from_file(str(ROOT / f"assets/backgrounds/{bg_id}.png"), W, H, hue)
        self.bokeh = Bokeh.make(sub_rng(seed, "bokeh"), W, H)
        self.vig = I.vignette_mask(W, H, 0.10)

    def base(self, t: float, zoom: float = 1.0, shake=(0.0, 0.0)) -> tuple[np.ndarray, Camera]:
        cam = Camera(self.W, self.H, zoom=zoom, shake=shake)
        c = self.bg.frame(cam, drift_px=-6.0 * t)
        f = int(round(t * FPS))
        self.bokeh.draw(c, f, FPS, self.bm.ibi_at(t) * FPS, cam)
        return c, cam

    def finish(self, c: np.ndarray) -> np.ndarray:
        I.apply_bloom(c, 244, 0.10)
        I.apply_vignette(c, self.vig)
        return c


def _whip_blur(c: np.ndarray, dx_prev: float, dx: float) -> np.ndarray:
    k = int(min(abs(dx - dx_prev) * 0.35, 0.2 * c.shape[1]))
    return cv2.blur(c, (k, 1)) if k > 2 else c


# ───────────────────────── intro scene ─────────────────────────
class IntroScene(_Scene):
    def __init__(self, plan: IntroPlan, mm: MusicMap, cast: list[KidSpec], W: int, H: int, seed: int,
                 bg_id: str = "sky_blue", font: str = "nunito", n_frames: int = 10**5):
        super().__init__(mm, W, H, bg_id, seed, hue=0.0)      # the intro hands over to block 1 on the same plate
        self.p, self.cast, self.font = plan, cast, font
        self.eyes = EyeBank()
        self.troupe = Troupe(mm, cast, list(plan.glyphs), W, H, seed, self.eyes, (plan.t0, plan.T1 + 2.0), n_frames,
                             font, formation_every_bars=2,
                             kid_formations=("circle",) if plan.variant == "circle" else ("line", "arc", "v"))
        self.kids = self.troupe.kids
        if plan.variant == "circle":
            self.kids.formation_override = "circle"
        self.kids.entry = self._kid_entry
        self.kids.freeze_from, self.kids.freeze_until = plan.freeze_t, plan.whip_t0 + 0.2
        self.bp0 = float(self.bm.beat_pos(plan.t0))
        self.compact = plan.bars <= 2
        # letters drop in after the kids; title pops on the voice bar's downbeat
        for j in range(4):                          # letters LAND on whole beats: the drop starts 9 frames earlier
            beat = (LETTER_BEATS_COMPACT if self.compact else LETTER_BEATS)[j]
            self.troupe.letter_enter[j] = float(self.bm.time_of_beat(self.bp0 + beat)) - DROP_F / FPS
        self.title_bank = LetterBank(0.19 * H)
        self.title_text = TextBank(ROOT / "assets/fonts/fredoka.ttf", int(0.085 * H))
        f_fr, f_wh = int(round(plan.freeze_t * FPS)), int(round(plan.whip_t0 * FPS))
        self.sparkles = Sparkles.make(sub_rng(seed, "spark"), (0.5 * W, 0.46 * H), 0.34 * W, f_fr, f_wh, n=10)
        self.confetti = Confetti.make(sub_rng(seed, "confetti"), int(round(plan.title_t * FPS)), (0.5 * W, 0.19 * H),
                                      H, [I.hex_rgb(c) for c in self.troupe.pal] + [(255, 212, 0)], n=44)
        self.a_bank = self.title_bank
        self.n_kids = len(cast)

    # entrances (kid k) -> (dx px, dy px, visible, moving)
    def _kid_entry(self, k: int, t: float):
        p, W, H = self.p, self.W, self.H
        bp = float(self.bm.beat_pos(t)) - self.bp0
        sb, dur = kid_schedule(p.variant, k, self.compact)
        if p.variant == "spotlight":
            return (0.0, 0.0, True, False)                      # already on stage; the spotlight reveals them
        u = float(np.clip((bp - sb) / dur, 0, 1))
        vis = bp >= sb - 1e-6
        if p.variant == "run_in":
            side = -1.0 if k % 2 == 0 else 1.0
            return (side * W * (1 - ease_out_quad(u)), 0.0, vis, 0 < u < 1)
        if p.variant == "parade":
            return (-1.0 * W * (1 - smoothstep(u)), 0.0, vis, 0 < u < 1)
        return (0.0, -1.3 * H * (1 - ease_in_quad(u)), vis, False)       # circle: kids drop in

    def _spotlight(self, c: np.ndarray, t: float) -> None:
        p = self.p
        if t >= p.title_t:
            k = 1.0 - smoothstep((t - p.title_t) / (0.9 * self.bm.ibi_at(t)))       # lights come up on the title
        else:
            k = 1.0
        if k <= 0.01:
            return
        H, W = c.shape[:2]
        bp = int(np.floor(float(self.bm.beat_pos(t)) - self.bp0))
        sh, sw = H // 4, W // 4
        mask = np.full((sh, sw), 0.22, np.float32)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        n = self.n_kids
        for off in (0, 1):                                     # two roaming spots, one beat apart
            kid = (bp + off * 2) % n
            x, fy, bu, _ = self.kids.place(kid, t)
            r = 0.13 * sw * 4 / 4
            d = np.hypot((xx - x / 4) / (r * 1.5), (yy - (fy - 0.25 * H) / 4) / (r * 2.2))
            mask = np.maximum(mask, np.clip(1.2 - d, 0, 1))
        mask = cv2.GaussianBlur(mask, (0, 0), 4)
        m = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)
        m = 1.0 - k * (1.0 - m)
        c[:] = np.clip(c.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)

    def render(self, t: float) -> np.ndarray:
        p, W, H = self.p, self.W, self.H
        f = int(round(t * FPS))
        if t < p.t0:                                                    # pre-roll: fade in from white over bokeh
            c, cam = self.base(t, 1.0)
            # quick ease-out fade (0.5 s): changes on every frame (a smoothstep tail sat saturated at white for ~13
            # frames after the bloom clamp -> a frozen opening)
            a = (1.0 - min(t / 0.5, 1.0)) ** 2 * 0.92
            c[:] = np.clip(c.astype(np.float32) * (1 - a) + 255 * a, 0, 255).astype(np.uint8)
            return self.finish(c)
        u = (t - p.t0) / max(p.T1 - p.t0, 1e-6)
        c, cam = self.base(t, 1.0 + 0.03 * u)
        # whip: everything slides left, ease-in-cubic over 6 frames, ends exactly on the downbeat
        w0 = (t - p.whip_t0) * FPS / WHIP_F
        dx = A.WHIP_DX_W * W * ease_in_cubic(w0) if w0 > 0 else 0.0
        dxp = A.WHIP_DX_W * W * ease_in_cubic(w0 - 1 / WHIP_F) if w0 - 1 / WHIP_F > 0 else 0.0
        self.kids.global_dx = dx
        self.troupe.draw_letters(c, t, dx, freeze=(p.freeze_t, p.whip_t0 + 0.2))
        self.kids.draw(c, t)
        self._title(c, t, dx)
        self.confetti.draw(c, f, cam, H)
        self.sparkles.draw(c, f, cam, H)
        if p.variant == "spotlight":
            self._spotlight(c, t)
        if t >= p.whip_t0:
            c = _whip_blur(c, dxp, dx)
            self._a_lands(c, f, cam)
        return self.finish(c)

    def _title(self, c: np.ndarray, t: float, dx: float) -> None:
        """3D 'ABC SONG' on one row above everyone's heads; pops (0 -> 1.2 -> 0.92 -> 1) on the downbeat."""
        p = self.p
        if t < p.title_t:
            return
        f0, f = int(round(p.title_t * FPS)), int(round(t * FPS))
        if A.pop_scale(f - f0) <= 0.02:
            return
        bob = 1.0 + 0.025 * math.sin(math.tau * float(self.bm.phase(t))) * (1 if f - f0 > 12 else 0)
        sps = [self.title_bank.get(self.font, g, self.troupe.pal[i]) for i, g in enumerate("ABC")]
        txt = self.title_text.render([("SONG", (106, 21, 200))])
        gap = 0.010 * self.W
        widths = [sp.img.shape[1] * 0.80 for sp in sps] + [txt.img.shape[1] * 0.95]
        total = sum(widths) + gap * (len(widths) - 1)
        x = 0.5 * self.W - total / 2 + dx
        base_y = 0.185 * self.H
        for i, sp in enumerate(sps):
            cx = x + widths[i] / 2
            stag = A.pop_scale(f - f0 - 2 * i)               # 2-frame stagger between letters
            M = I.affine(sp.origin, (cx, base_y), stag * bob, stag * bob, (-4 + 4 * i) * 0.6)
            I.draw(c, sp.img, M)
            x += widths[i] + gap
        s_txt = A.pop_scale(f - f0 - 8)
        if s_txt > 0.02:
            M = I.affine(txt.origin, (x + widths[3] / 2, base_y - 0.01 * self.H), s_txt * bob, s_txt * bob)
            I.draw(c, txt.img, M)

    def _a_lands(self, c: np.ndarray, f: int, cam: Camera) -> None:
        """The first letter of block 1 drops in during the whip and LANDS exactly on the downbeat frame."""
        p, W, H = self.p, self.W, self.H
        f0 = int(round(p.a_drop_t0 * FPS))
        x = 0.22 * W
        dp = A.drop_in(f, f0, x, 0.82 * H, H)
        if dp is None:
            return
        sp = self.a_bank.get(self.font, "A", self.troupe.pal[0])
        sp2 = LetterBank(0.62 * H).get(self.font, "A", self.troupe.pal[0])
        del sp
        M = I.affine(sp2.origin, (dp.x, dp.y), dp.sx, dp.sy, dp.rot)
        I.draw(c, sp2.img, M)

    # ── audio schedule ──────────────────────────────────────────────────────
    def sfx_events(self) -> list[SfxEvent]:
        p, bm = self.p, self.bm
        ev: list[SfxEvent] = []
        for j, te in enumerate(self.troupe.letter_enter):
            if te is not None:
                ev.append(SfxEvent(te, "whoosh", 0.6))
                ev.append(SfxEvent(te + DROP_F / FPS, "boing", 0.9, [0, 2, 4, 5][j]))      # landing = on the beat
        for k in range(self.n_kids):
            sb, dur = kid_schedule(p.variant, k, self.compact)
            if dur:
                ev.append(SfxEvent(float(bm.time_of_beat(self.bp0 + sb + dur)), "boing", 0.45, 7))
        ev.append(SfxEvent(p.title_t, "pop", 1.0))
        ev.append(SfxEvent(p.title_t, "confetti", 0.6))
        ev.append(SfxEvent(p.freeze_t, "sparkle", 0.8))
        ev.append(SfxEvent(p.whip_t0, "whoosh", 0.9))                 # the pan LANDS on the downbeat (T1)
        ev.append(SfxEvent(p.a_drop_t0, "whoosh", 0.5))
        ev.append(SfxEvent(p.T1, "boing", 1.0))                       # A lands exactly on the downbeat
        return sorted(ev, key=lambda e: (e.t, e.name))

    def beat_events(self) -> list[tuple[str, float]]:
        """(name, time) of events that must sit on a beat — used by the inline QA gate."""
        p = self.p
        out = [("title", p.title_t), ("freeze", p.freeze_t), ("A-lands", p.T1),
               ("whip-lands", p.whip_t0 + WHIP_F / FPS)]
        for j, te in enumerate(self.troupe.letter_enter):
            if te is not None:
                out.append((f"letter{j}-lands", te + DROP_F / FPS))
        for k in range(self.n_kids):
            sb, dur = kid_schedule(p.variant, k, self.compact)
            if dur:
                out.append((f"kid{k}-arrives", float(self.bm.time_of_beat(self.bp0 + sb + dur))))
        return out

    def voice(self) -> tuple[float, np.ndarray, tuple[float, float]]:
        p = self.p
        return p.voice_t, p.line.audio, (p.voice_t, p.bar_t[p.voice_bar + 1])

    def landing_frame(self) -> int:
        return int(round(self.p.a_drop_t0 * FPS)) + 9


# ───────────────────────── chorus ─────────────────────────
class ChorusScene(_Scene):
    """High-energy section: everyone dances, confetti on downbeats, faster camera push."""

    def __init__(self, mm: MusicMap, cast: list[KidSpec], glyphs: str, t0: float, t1: float, W: int, H: int,
                 seed: int, bg_id: str = "sky_blue", font: str = "nunito", recital: list | None = None):
        super().__init__(mm, W, H, bg_id, seed)
        self.t0, self.t1 = t0, t1
        self.font = font
        self.recital = sorted(recital) if recital else []             # [(time, letter)] sung letter names
        self.big = LetterBank(0.36 * H) if self.recital else None
        self.eyes = EyeBank()
        self.troupe = Troupe(mm, cast, list(glyphs), W, H, seed, self.eyes, (t0, t1 + 1.0), font=font,
                             formation_every_bars=1)
        self.troupe.kids.amp_scale = 1.15
        for j in range(len(glyphs)):
            self.troupe.letter_enter[j] = t0 - 1.0
        cols = [I.hex_rgb(c) for c in self.troupe.pal] + [(255, 212, 0)]
        self.downbeats = [float(b) for b in self.bm.bar_starts if t0 <= b < t1]
        rng = sub_rng(seed, "chorus-confetti")
        self.bursts = [Confetti.make(rng, int(round(b * FPS)), (float(rng.uniform(0.25, 0.75)) * W, 0.28 * H), H, cols,
                                     n=30) for b in self.downbeats]

    def render(self, t: float) -> np.ndarray:
        H = self.H
        f = int(round(t * FPS))
        u = float(np.clip((t - self.t0) / max(self.t1 - self.t0, 1e-6), 0, 1))
        pulse = 0.012 * (1.0 - float(self.bm.phase(t))) ** 3                   # kick-sized push on every beat
        c, cam = self.base(t, 1.0 + 0.09 * u + pulse)
        self.troupe.draw_letters(c, t)
        self.troupe.kids.draw(c, t)
        for b in self.bursts:
            b.draw(c, f, cam, H)
        self._recital_letter(c, t, f)
        return self.finish(c)

    def _recital_letter(self, c: np.ndarray, t: float, f: int) -> None:
        """While the song recites A–Z, the letter being named pops on every word (on the sung time)."""
        if not self.recital:
            return
        cur = None
        for i, (ts, L) in enumerate(self.recital):
            if ts <= t:
                cur = (i, ts, L)
            else:
                break
        if cur is None or t > self.recital[-1][0] + 0.9:
            return
        i, ts, L = cur
        s = A.pop_scale(f - int(round(ts * FPS)))
        if s <= 0.02:
            return
        sp = self.big.get(self.font, L, self.troupe.pal[(ord(L) - 65) % len(self.troupe.pal)])
        M = I.affine(sp.origin, (0.5 * self.W, 0.46 * self.H), s, s, (-1) ** i * 4 * (1 - min(s, 1.0)))
        I.draw(c, sp.img, M)

    def sfx_events(self) -> list[SfxEvent]:
        return [SfxEvent(b, "confetti", 0.5) for b in self.downbeats]


# ───────────────────────── outro ─────────────────────────
def outro_times(mm: MusicMap, t0: float = 0.0) -> dict:
    """Key outro times, all on downbeats: out start, goodbye line, subscribe start, 1-bar hold; fade start from
    the song's own ending (last time the energy is still > 0.15)."""
    bm = mm.beatmap
    bars = bm.bar_starts
    ok = bars[(bars >= t0) & (bars <= mm.duration - 1.0)]
    hold = float(ok[-1]) if len(ok) else max(t0, mm.duration - 2.0)
    sub = float(ok[-4]) if len(ok) >= 4 else t0
    bye = float(ok[-5]) if len(ok) >= 5 else t0
    out0 = float(ok[-8]) if len(ok) >= 8 else None
    e = np.where(mm.energy > 0.15)[0]
    tail = float(e[-1]) / 30.0 if len(e) else mm.duration
    fade0 = float(np.clip(max(tail - 0.5, hold), hold, mm.duration - 1.0))
    return {"t_out0": out0, "bye_t": bye, "sub_t": sub, "hold_t": hold, "fade0": fade0,
            "bar_s": float(bm.bar_seconds_at(bye))}


class OutroScene(_Scene):
    def __init__(self, mm: MusicMap, cast: list[KidSpec], t0: float, W: int, H: int, seed: int, line: Line,
                 times: dict, bg_id: str = "sky_blue", font: str = "nunito", glyphs: str = "ABCD"):
        super().__init__(mm, W, H, bg_id, seed)
        bm = self.bm
        self.t0, self.dur = t0, mm.duration
        self.bye_t, self.sub_t, self.hold_t, self.fade0 = times["bye_t"], times["sub_t"], times["hold_t"], times["fade0"]
        self.line = line
        self.eyes = EyeBank()
        self.troupe = Troupe(mm, cast, list(glyphs), W, H, seed, self.eyes, (t0, mm.duration + 1.0), font=font,
                             formation_every_bars=4, kid_formations=("line", "arc"),
                             forced_moves=("wave", "cheer", "sway"),
                             forced_after=self.bye_t - bm.bar_seconds_at(self.bye_t))
        for j in range(len(glyphs)):
            self.troupe.letter_enter[j] = t0 - 1.0
        self.sparkle = Sparkles.make(sub_rng(seed, "outro-spark"), (0.5 * W, 0.45 * H), 0.36 * W,
                                     int(round(self.hold_t * FPS)), int(round(mm.duration * FPS)), n=10)

    def render(self, t: float) -> np.ndarray:
        W, H = self.W, self.H
        f = int(round(t * FPS))
        c, cam = self.base(t, 1.0 + 0.02 * float(np.clip((t - self.t0) / max(self.dur - self.t0, 1), 0, 1)))
        self.troupe.draw_letters(c, t)
        self.troupe.kids.draw(c, t)
        if t >= self.sub_t:
            beats = float(self.bm.beat_pos(t) - self.bm.beat_pos(self.sub_t))
            SUB.draw(c, beats, (0.5 * W, 0.17 * H))             # top of frame: clear of every face
        self.sparkle.draw(c, f, cam, H)
        if t >= self.fade0:                                   # fade with the song's own ending
            a = float(np.clip((t - self.fade0) / max(self.dur - self.fade0, 0.5), 0, 1))
            c[:] = np.clip(c.astype(np.float32) * (1 - a) + 255 * a, 0, 255).astype(np.uint8)
        return self.finish(c)

    def sfx_events(self) -> list[SfxEvent]:
        beats = self.bm.time_of_beat(self.bm.beat_pos(self.sub_t) + np.array([0.0, 3.0, 3.0]))
        return [SfxEvent(float(beats[0]), "pop", 0.9), SfxEvent(float(beats[1]), "pop", 0.6),
                SfxEvent(float(beats[2]), "sparkle", 0.8), SfxEvent(self.hold_t, "sparkle", 0.6)]

    def voice(self) -> tuple[float, np.ndarray, tuple[float, float]]:
        return self.bye_t, self.line.audio, (self.bye_t, self.bye_t + len(self.line.audio) / 48000)
