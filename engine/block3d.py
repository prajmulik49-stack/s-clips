"""One letter block generated and rendered live (spec v3, M3): plan (director) + frame renderer.

Timeline (beats at the block's BPM): upper letter DROPS and lands -> lower letter POPS -> the object GROWS between them
(eyes open, pupil physics) -> caption pops -> everything bobs on the beat -> WIPE to a macro "studio" shot of the
word's own generated object (footage ladder rung 5, the placeholder until the real footage pool exists in M5).
Everything is a pure function of the frame number and the plan.
"""
from __future__ import annotations

import colorsys
import dataclasses
from dataclasses import dataclass

import numpy as np

from engine.color import delta_e_hex
from engine.compose import easing as E
from engine.geom.grammar import GRAMMARS, Built
from engine.geom.legibility import legible_fonts
from engine.geom.text import font_paths
from engine.render.eyes3d import EyeRig, eye_parts
from engine.render.gl import GL
from engine.render.letters3d import (
    LetterBody,
    LetterLook,
    Placed,
    Stage,
    build_letter_body,
    release_parts,
    stage_scene,
)
from engine.render.objects3d import fingerprint_image, object_parts
from engine.render.stage3d import STAGE_SPEC, hsv, make_stage, palette, to_hex
from engine.render.textquad import make_texture
from engine.render.toy import Lights, ToyRenderer
from engine.render.yuv import YuvPacker
from engine.unique import genome as G
from engine.unique.fingerprint import dhash64, too_similar
from engine.unique.store import GenomeStore, choose

FPS = 30
ACTIONS = ("hop", "sway", "spin", "wiggle", "walk_bob")


def letter_spec() -> G.Spec:
    stems = sorted(p.stem for p in font_paths())
    return G.Spec([
        G.C("font", stems, w=1.5), G.F("depth", 0.16, 0.5), G.F("bevel", 0.025, 0.09, w=0.7),
        G.C("pattern", ["solid", "solid", "gradient", "stripes", "dots", "speckle", "rainbow"]), G.F("pscale", 1.6, 4.5, w=0.5),
        G.F("pphase", -0.3, 0.3, w=0.3), G.H("tint_h", w=2.0), G.F("tint_s", 0.7, 0.98, w=0.6), G.F("tint_v", 0.8, 1.0, w=0.5),
        G.H("col2_h", w=1.0), G.F("spec", 0.25, 0.9, w=0.6), G.F("shin", 20.0, 110.0, w=0.5), G.F("rim", 0.08, 0.4, w=0.4),
        G.F("eye_scale", 0.85, 1.25, w=0.5), G.F("pupil_x", -0.5, 0.5, w=0.2), G.F("pupil_y", -0.4, 0.4, w=0.2)])


def look_from_genome(g: dict, char: str) -> LetterLook:
    font = next(p for p in font_paths() if p.stem == g["font"])
    return LetterLook(font=font, char=char, depth=g["depth"], bevel=g["bevel"], tint=hsv(g["tint_h"], g["tint_s"], g["tint_v"]),
                      col2=hsv(g["col2_h"], 0.8, 0.98), pattern=g["pattern"], pscale=g["pscale"], pphase=g["pphase"],
                      spec=g["spec"], shin=g["shin"], rim=g["rim"], pupil=(g["pupil_x"], g["pupil_y"]), eye_scale=g["eye_scale"])


@dataclass
class BlockPlan:
    seed: int
    letter: str
    word: str
    grammar: str
    bpm: float
    stage_g: dict
    upper_g: dict
    lower_g: dict
    obj_g: dict
    action: str
    entrance: str
    wipe_kind: int
    caption: tuple[tuple[float, float, float], tuple[float, float, float]]
    obj_hash: int | None = None
    notes: list[str] = dataclasses.field(default_factory=list)

    @property
    def beat_f(self) -> float:
        return FPS * 60.0 / self.bpm

    @property
    def n_frames(self) -> int:
        return int(round(8 * self.beat_f))


def plan_block(seed: int, letter: str, word: str, grammar: str, store: GenomeStore | None = None, bpm: float = 116.0,
               fp_fn=None, log=lambda *a: None) -> BlockPlan:
    """The creative director for one block: every choice goes through the uniqueness engine."""
    rng = np.random.Generator(np.random.PCG64(seed))
    hist = (lambda kind, w, gname, spec: store.history(kind, w, gname, spec)) if store else \
        (lambda kind, w, gname, spec: np.zeros((0, spec.dim)))
    # 1) stage
    stage_g, _ = choose(STAGE_SPEC, rng, hist("stage", "*", "stage", STAGE_SPEC), None, 8)
    pal = palette(stage_g)
    # 2) letters: fonts that read as the letter in BOTH cases, colours from the stage's accents
    lspec = letter_spec()
    up, lo = letter.upper(), letter.lower()
    fonts = [p.stem for p in legible_fonts(up) if p in legible_fonts(lo)] or [p.stem for p in font_paths()]
    accent_h = [colorsys.rgb_to_hsv(*c)[0] for c in pal["accents"]]
    arcs = [(h - 0.025, h + 0.025) for h in accent_h]
    restrict = {"font": fonts, "tint_h": arcs}
    chosen = []
    for _which in ("upper", "lower"):
        h = hist("letter", letter, "letter", lspec)
        for g_prev in chosen:
            h = np.vstack([h, G.encode(lspec, g_prev)[None, :]])
        for _try in range(12):
            g, _d = choose(lspec, rng, h, restrict, 8)
            tint = to_hex(hsv(g["tint_h"], g["tint_s"], g["tint_v"]))
            if delta_e_hex(tint, to_hex(pal["mid"])) >= 30:
                break
        chosen.append(g)
    # 3) the object (maximin + perceptual hash check: redraw once when it looks like a previous one)
    gr = GRAMMARS[grammar]
    ospec = gr.spec
    oh = hist("object", word, grammar, ospec)
    og, _ = choose(ospec, rng, oh, gr.restrict(word), 8)
    ohash = None
    if fp_fn is not None:
        known = store.hashes("object", word) if store else []
        for attempt in range(2):
            ohash = fp_fn(og)
            if not too_similar(ohash, known) or attempt == 1:
                break
            log(f"  object looks like an earlier {word} (hash): redrawing")
            og, _ = choose(ospec, rng, oh, gr.restrict(word), 16)
    # 4) motion + captions
    action = ACTIONS[int(rng.integers(0, len(ACTIONS)))]
    entrance = ["pop", "drop"][int(rng.integers(0, 2))]
    cols = []
    for k in range(2):
        c = pal["accents"][int(rng.integers(0, len(pal["accents"])))]
        cols.append(tuple(0.62 * x for x in c) if k == 0 else tuple(0.5 * x for x in pal["accents"][-1 - int(rng.integers(0, len(pal["accents"])))]))
    return BlockPlan(seed, letter, word, grammar, bpm, stage_g, chosen[0], chosen[1], og, action, entrance,
                     int(rng.integers(0, 3)), (cols[0], cols[1]), ohash)


def commit_plan(store: GenomeStore, plan: BlockPlan, video: str = "") -> None:
    """Persist the genomes the video actually used (so the next video avoids them)."""
    lspec = letter_spec()
    store.add("stage", "*", "stage", STAGE_SPEC, plan.stage_g, None, video)
    store.add("letter", plan.letter, "letter", lspec, plan.upper_g, None, video)
    store.add("letter", plan.letter, "letter", lspec, plan.lower_g, None, video)
    store.add("object", plan.word, plan.grammar, GRAMMARS[plan.grammar].spec, plan.obj_g, plan.obj_hash, video)


# ───────────────────────── rendering ─────────────────────────
class Block3D:
    def __init__(self, tr: ToyRenderer, plan: BlockPlan, gl_a: GL, gl_b: GL):
        self.tr, self.plan, self.gl_a, self.gl_b = tr, plan, gl_a, gl_b
        ctx = tr.ctx
        self.stage0, self.pal = make_stage(plan.stage_g)
        self.beat = plan.beat_f
        up_look = look_from_genome(plan.upper_g, plan.letter.upper())
        lo_look = look_from_genome(plan.lower_g, plan.letter.lower())
        self.up: LetterBody = build_letter_body(tr, up_look)
        self.lo: LetterBody = build_letter_body(tr, lo_look)
        gr = GRAMMARS[plan.grammar]
        self.built: Built = gr.build(plan.obj_g, plan.word)
        self.obj_parts = object_parts(tr, self.built, eyes=False)
        # timeline (frames)
        b = self.beat
        self.f_up_land = 9
        self.f_lo = int(round(1.0 * b)) + 4
        self.f_obj = int(round(2.0 * b)) + 2
        self.f_cap = self.f_obj + int(round(0.45 * b))
        self.f_wipe = int(round(5.0 * b))
        self.wipe_len = 9
        self.n = plan.n_frames
        rng = np.random.Generator(np.random.PCG64(plan.seed ^ 0x5EED))
        self.rigs = {k: EyeRig(np.random.Generator(np.random.PCG64(int(rng.integers(1, 2**31)))), self.n, self._accel(k), FPS)
                     for k in ("up", "lo", "obj")}
        self.cap_tex, self.cap_aspect = make_texture(
            ctx, [(f"{plan.letter.upper()} {plan.letter.lower()}", plan.caption[0]), (plan.word, plan.caption[1])], 128)
        self.W, self.H = gl_a.W, gl_a.H
        self.out_tex = ctx.texture((self.W, self.H), 4)
        self.out_fbo = ctx.framebuffer([self.out_tex])
        self._buf = np.empty((self.H, self.W, 4), np.uint8)
        self.yuv = YuvPacker(ctx, self.W, self.H)

    # ── poses ───────────────────────────────────────────────────────────────
    def kick(self, f: float) -> float:
        """0..1 pulse that peaks on every beat and decays over ~5 frames."""
        ph = (f % self.beat)
        return float(np.exp(-ph / 4.0))

    def up_pose(self, f: int) -> dict:
        fl = self.f_up_land
        if f < fl:
            u = f / fl
            y, sq, sx = 5.2 * (1 - u * u), 1.0 + 0.12 * u, 1.0 - 0.04 * u        # falling, stretching
        else:
            d = f - fl
            sq = 1.0 - 0.34 * np.exp(-d / 3.2) * np.cos(d / 1.9)                   # squash + spring settle
            sx = 1.0 + 0.16 * np.exp(-d / 3.2) * np.cos(d / 1.9)
            y = 0.0
        k = self.kick(max(f - fl, 0) + 0.0) if f >= fl else 0.0
        return {"pos": (-1.78, y, 0.0), "sq": sq * (1 - 0.05 * k), "sx": sx * (1 + 0.025 * k),
                "roll": 2.5 * np.sin(2 * np.pi * f / (2 * self.beat) + 0.3) if f >= fl else 0.0, "s": 1.32, "yaw": 14 + 5 * np.sin(f / 22)}

    def lo_pose(self, f: int) -> dict:
        u = np.clip((f - self.f_lo) / 10.0, 0, 1)
        s = E.ease_out_back(float(u), 2.6) if f >= self.f_lo else 0.0
        k = self.kick(f)
        return {"pos": (1.78, 0.0, 0.0), "sq": 1 - 0.05 * k, "sx": 1 + 0.025 * k, "s": 1.32 * 1.16 * max(s, 0.0),
                "roll": -2.5 * np.sin(2 * np.pi * f / (2 * self.beat) + 1.1) if f >= self.f_lo else 0.0, "yaw": -14 + 5 * np.sin(f / 19)}

    def obj_pose(self, f: int) -> dict:
        u = np.clip((f - self.f_obj) / 14.0, 0, 1)
        grow = E.ease_out_back(float(u), 2.2) if f >= self.f_obj else 0.0
        bt = max(f - self.f_obj, 0) / self.beat
        a = self.plan.action
        dy = roll = yaw = 0.0
        sq = sx = 1.0
        if f >= self.f_obj + 10:
            if a == "hop":
                h = abs(np.sin(np.pi * bt))
                dy, sq, sx = 0.16 * h, 1.0 + 0.06 * h - 0.18 * (1 - h) ** 6, 1.0 - 0.03 * h + 0.1 * (1 - h) ** 6
            elif a == "sway":
                roll = 7.0 * np.sin(2 * np.pi * bt / 2.0)
            elif a == "spin":
                yaw = 360.0 * (bt / 4.0)
            elif a == "wiggle":
                roll = 8.0 * np.sin(2 * np.pi * bt * 2.0)
            else:
                dy, roll = 0.045 * abs(np.sin(2 * np.pi * bt)), 4.0 * np.sin(np.pi * bt)
        return {"pos": (0.0, dy, 0.25), "sq": sq, "sx": sx, "s": grow, "roll": roll, "yaw": 18 + yaw}

    def _accel(self, which: str):
        pose = {"up": self.up_pose, "lo": self.lo_pose, "obj": self.obj_pose}[which]

        def at(f: int) -> tuple[float, float]:
            def y(g):
                p = pose(max(g, 0))
                return p["pos"][1] * 6.0 + (p["sq"] - 1.0) * 10.0 + p["roll"] * 0.12
            return 0.0, y(f) - 2 * y(f - 1) + y(f - 2)
        return at

    # ── frame ───────────────────────────────────────────────────────────────
    def _stage_at(self, f: int, macro: bool) -> Stage:
        s = dataclasses.replace(self.stage0)
        t = f / FPS
        s.t = t
        az = self.stage0.lights.key_dir[0] + 0.25 * np.sin(t * 0.9)
        s.lights = Lights(key_dir=(az, *self.stage0.lights.key_dir[1:]), key_col=self.stage0.lights.key_col,
                          fill_col=self.stage0.lights.fill_col, sky=self.stage0.lights.sky, ground=self.stage0.lights.ground)
        if not macro:
            k = self.kick(f)
            push = self.plan.stage_g["push"] * f / max(self.n, 1)
            shake = 0.012 * self.plan.stage_g["shake"] * k * np.array([np.sin(f * 2.1), np.cos(f * 1.7)])
            s.eye = (self.stage0.eye[0] + shake[0], self.stage0.eye[1] + shake[1], self.stage0.eye[2] * (1 - push))
        else:
            tm = max(f - self.f_wipe, 0)
            s.top = tuple(0.20 * c for c in self.pal["top"])
            s.mid = tuple(0.42 * c for c in self.pal["mid"])
            s.bot = tuple(0.30 * c for c in self.pal["bot"])
            s.glow = (0.5, 0.55)
            s.glow_col = tuple(min(1.0, 0.8 * c + 0.2) for c in self.pal["accents"][0])
            s.floor = tuple(0.28 * c for c in self.pal["floor"])
            s.floor2 = s.floor
            s.floor_kind = "plain"
            s.reflectivity = 0.6
            s.lights = Lights(key_dir=(1.3 * np.sin(tm / 17.0), 0.9, 0.8), key_col=(1.15, 1.08, 1.0), fill_col=(0.25, 0.3, 0.45),
                              sky=(0.25, 0.26, 0.34), ground=(0.12, 0.12, 0.14))
            s.eye = (0.30 - 0.004 * tm, 0.50, 3.3 - 0.008 * tm)
            s.target = (0.0, 0.50, 0.0)
            s.fov = 32.0
        return s

    def _letter_item(self, body: LetterBody, pose: dict, rig: EyeRig, f: int) -> Placed | None:
        if pose["s"] < 1e-3:
            return None
        pupil, lid = rig.state(f)
        parts = [body.part, *eye_parts(self.tr, (body.eye_xy[0], body.eye_xy[1], body.eye_z), body.eye_radius,
                                       body.eye_radius * 2.25, pupil, lid)]
        return Placed(parts, pose["pos"], yaw=pose["yaw"], scale_=pose["s"], squash=pose["sq"], roll=pose["roll"], sx=pose["sx"])

    def _object_item(self, pose: dict, f: int, scale_mul: float = 1.0, yaw_add: float = 0.0, pos=None) -> Placed | None:
        if pose["s"] < 1e-3:
            return None
        pupil, lid = self.rigs["obj"].state(f)
        b = self.built
        parts = [*self.obj_parts, *eye_parts(self.tr, b.eye_pos, b.eye_radius, b.eye_gap, pupil, lid)]
        return Placed(parts, pos or pose["pos"], yaw=pose["yaw"] + yaw_add, scale_=pose["s"] * scale_mul, squash=pose["sq"],
                      roll=pose["roll"], sx=pose["sx"])

    def render_nv12(self, f: int) -> np.ndarray:
        """Encoder-ready NV12 frame (1.5H x W bytes, image top row first), valid until the next call."""
        self._compose(f)
        return self.yuv.pack(self.out_tex)

    def render(self, f: int) -> np.ndarray:
        """RGBA frame (bottom row first), valid until the next call."""
        self._compose(f)
        self.out_fbo.read_into(self._buf, components=4, alignment=1)
        return self._buf

    def _compose(self, f: int) -> None:
        tr, ga, gb = self.tr, self.gl_a, self.gl_b
        f = int(np.clip(f, 0, self.n - 1))
        wt = float(np.clip((f - self.f_wipe) / self.wipe_len, 0.0, 1.0))
        if wt < 1.0:
            items = [self._letter_item(self.up, self.up_pose(f), self.rigs["up"], f),
                     self._letter_item(self.lo, self.lo_pose(f), self.rigs["lo"], f),
                     self._object_item(self.obj_pose(f), f, 1.7, 0.0, None)]
            items = [i for i in items if i is not None]
            st = self._stage_at(f, False)
            ga.begin((*st.bot, 1.0))
            stage_scene(tr, st, items)
            if f >= self.f_cap:
                u = float(np.clip((f - self.f_cap) / 9.0, 0, 1))
                s = E.ease_out_back(u, 2.4)
                tr.draw_overlay(self.cap_tex, 0.0, -0.80, 0.8 * s, 0.8 * s / self.cap_aspect * (ga.W / ga.H), 1.0)
            ga.end()
        if wt > 0.0:
            pose = {"pos": (0.0, 0.0, 0.0), "sq": 1.0, "sx": 1.0, "s": 1.0, "roll": 0.0, "yaw": 0.0}
            tm = f - self.f_wipe
            it = self._object_item(pose, f, 1.05, 14.0 + 26.0 * np.sin(tm / 14.0), (0.0, 0.0, 0.0))
            st = self._stage_at(f, True)
            gb.begin((*st.bot, 1.0))
            stage_scene(tr, st, [it])
            gb.end()
        tr.composite(ga.tex, gb.tex, wt, self.plan.wipe_kind, self.out_fbo, 0.0)

    def release(self) -> None:
        for p in (self.up.part, self.lo.part):
            p.gpu.release()
        release_parts(self.obj_parts)
        self.cap_tex.release()
        self.yuv.release()
        self.out_fbo.release()
        self.out_tex.release()


def object_fingerprint_fn(gl: GL, tr: ToyRenderer, grammar: str, word: str):
    """Fingerprint callback for ``plan_block``: build the object, render it alone on flat grey, dHash it."""
    gr = GRAMMARS[grammar]

    def fn(genome: dict) -> int:
        built = gr.build(genome, word)
        parts = object_parts(tr, built)
        h = dhash64(fingerprint_image(gl, tr, parts))
        release_parts(parts)
        return h
    return fn


__all__ = ["Block3D", "BlockPlan", "commit_plan", "object_fingerprint_fn", "plan_block", "stage_scene"]
