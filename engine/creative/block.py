"""One letter block rendered live (spec v3 M3). The plan (engine/creative/director.py) carries every sampled style; this class
only evaluates them: drop / pop / grow entrances with spring settle, idle sway and on-beat squash, the object's own dance, eye
physics, camera genome, caption, a wipe to a macro "studio" shot (footage ladder rung 5 placeholder). Every frame is a pure
function of (plan, frame number). Per-frame code contains no creative literals - structure only.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from engine.core.consts import (
    ACCEL_ROLL,
    ACCEL_SQ,
    ACCEL_Y,
    BEAT_Q,
    CAP_FLOOR,
    CAP_MAX_H,
    FPS,
    FULL_TURN,
    GRACE_FRAMES,
    MAX_SEED,
    MIN_SQUASH,
    RGBA,
    SQUASH_POW,
    TAU,
)
from engine.core.curves import bezier_ease, pulse
from engine.core.params import build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog
from engine.creative.camera import cam_at
from engine.creative.director import BlockPlan
from engine.creative.letters import LetterBody, build_letter_body
from engine.creative.motion import enter_progress, enter_start
from engine.creative.stage import make_stage
from engine.geom.grammar import GRAMMARS, Built
from engine.geom.text import font_paths
from engine.render.eyes3d import EyeRig, eye_parts
from engine.render.gl import GL
from engine.render.letters3d import Placed, Stage, release_parts, stage_scene
from engine.render.objects3d import object_parts
from engine.render.textquad import make_texture
from engine.render.toy import Lights, ToyRenderer
from engine.render.yuv import YuvPacker


class Block3D:
    def __init__(self, tr: ToyRenderer, plan: BlockPlan, tree: SeedTree, log: ParamLog | None, gl_a: GL, gl_b: GL, footage=None):
        self.tr, self.plan, self.gl_a, self.gl_b = tr, plan, gl_a, gl_b
        ctx = tr.ctx
        node = lambda n: tree.node(plan.nodes[n])  # noqa: E731
        with build_context(tree.node(f"video/block/{plan.k}/stagebuild"), log):
            self.stage0, self.pal = make_stage(plan.stage_g)
        self.beat = plan.beat_f
        self.n = plan.n_frames
        tl = plan.timeline
        if tl.frames:                                                # lyric-driven: frames already on the real beat map
            fm = tl.frames
            self.f_hit = {k: int(fm[k]) for k in ("up", "lo", "obj", "cap")}
            self.f_wipe, self.wipe_len = int(fm["wipe"]), max(int(fm["wipe_len"]), 1)
        else:
            self.f_hit = {k: self.fr(q) for k, q in (("up", tl.up_q), ("lo", tl.lo_q), ("obj", tl.obj_q), ("cap", tl.cap_q))}
            self.f_wipe, self.wipe_len = self.fr(tl.wipe_q), max(self.fr(tl.wipe_len_q), 1)
        with build_context(node("letter_upper"), log):
            self.up: LetterBody = build_letter_body(tr, plan.upper_g, plan.letter.upper())
        with build_context(node("letter_lower"), log):
            self.lo: LetterBody = build_letter_body(tr, plan.lower_g, plan.letter.lower())
        self.built: Built = GRAMMARS[plan.grammar].build(plan.obj_g, plan.build_word or plan.word, node("object"), log)
        self.obj_parts = object_parts(tr, self.built, eyes=False)
        rng = np.random.default_rng(np.random.SeedSequence(tree.seed, spawn_key=(plan.k,)))
        styles = {"up": self.up.eye_style, "lo": self.lo.eye_style, "obj": self.built.eye_style}
        self.rigs = {k: EyeRig(np.random.default_rng(int(rng.integers(1, MAX_SEED))), self.n, self._accel(k), styles[k], FPS, styles[k].blink_min)
                     for k in ("up", "lo", "obj")}
        c = plan.caption
        font = next(p for p in font_paths() if p.stem == c.font)
        self.cap_tex, self.cap_aspect = make_texture(ctx, [(f"{plan.letter.upper()}{c.sep}{plan.letter.lower()}", c.colors[0]), (plan.word, c.colors[1])], c.px, font, c.stroke)
        self.W, self.H = gl_a.W, gl_a.H
        self.footage = footage                                       # FootageShot (ladder rungs 1-4) or None = 3D macro shot (rung 5)
        self.foot_tex = ctx.texture((self.W, self.H), 3) if footage is not None else None
        self.out_tex = ctx.texture((self.W, self.H), RGBA)
        self.out_fbo = ctx.framebuffer([self.out_tex])
        self._buf = np.empty((self.H, self.W, RGBA), np.uint8)
        self.yuv = YuvPacker(ctx, self.W, self.H)
        tr.set_look(plan.look)

    def fr(self, q: float) -> int:
        return int(round(q * BEAT_Q * self.beat))

    # ── poses ───────────────────────────────────────────────────────────────
    def _kick(self, f: float, since: float, key: str) -> float:
        return pulse((f - since) % self.beat, self.plan.idle[key].kick_decay) if f >= since else 0.0

    def _letter(self, f: int, key: str, sign: float, scale: float) -> dict:
        lay, st, idl = self.plan.layout, self.plan.enter[key], self.plan.idle[key]
        hit = self.f_hit[key]
        val, settle = enter_progress(st, f, hit, self.beat, FPS)
        started = f >= enter_start(st, hit, self.beat)
        bt = (f - hit) / self.beat
        k = self._kick(f, hit, key)
        if key == "up":                                              # drops in from above and squashes on the hit
            y = lay.drop_h * (1 - val) * st.amp if f < hit else 0.0
            sq = (1 + st.stretch * max(val, 0.0)) if f < hit else 1 - st.squash * settle
            s = scale if started else 0.0
        else:                                                        # pops in with overshoot
            y, sq = 0.0, 1 - st.squash * settle * float(f >= hit)
            s = scale * max(val, 0.0) * (1.0 if started else 0.0)
        sq *= 1 - idl.kick_squash * k
        sx = 1 / np.sqrt(max(sq, MIN_SQUASH)) * (1 + idl.kick_stretch * k)
        after = f >= hit
        return {"pos": (sign * lay.x_sep, y + (idl.bob_amp * abs(np.sin(np.pi * bt)) if after else 0.0), 0.0), "sq": sq, "sx": sx, "s": s,
                "roll": idl.roll_amp * np.sin(TAU * bt / idl.roll_beats + idl.roll_phase) if after else 0.0,
                "yaw": sign * -idl.yaw_base + idl.yaw_wobble * np.sin(f / idl.yaw_period)}

    def up_pose(self, f: int) -> dict:
        return self._letter(f, "up", -1.0 if not self.plan.layout.swap_sides else 1.0, self.plan.layout.up_scale)

    def lo_pose(self, f: int) -> dict:
        return self._letter(f, "lo", 1.0 if not self.plan.layout.swap_sides else -1.0, self.plan.layout.up_scale * self.plan.layout.lo_ratio)

    def obj_pose(self, f: int) -> dict:
        lay, st, act = self.plan.layout, self.plan.enter["obj"], self.plan.action
        hit = self.f_hit["obj"]
        val, settle = enter_progress(st, f, hit, self.beat, FPS)
        grow = max(val, 0.0) * st.amp * (1.0 if f >= enter_start(st, hit, self.beat) else 0.0)
        bt = max(f - hit, 0) / self.beat
        dy = roll = yaw = 0.0
        sq = 1 - st.squash * settle * float(f >= hit)
        if f >= hit + GRACE_FRAMES:
            if act.kind == "hop":
                h = abs(np.sin(np.pi * bt))
                dy, sq = act.hop_h * h, 1 + act.hop_squash * (h - (1 - h) ** SQUASH_POW)
            elif act.kind == "sway":
                roll = act.sway_amp * np.sin(TAU * bt / act.sway_beats)
            elif act.kind == "spin":
                yaw = FULL_TURN * (bt / act.spin_beats)
            elif act.kind == "wiggle":
                roll = act.wiggle_amp * np.sin(TAU * bt * act.wiggle_rate)
            else:
                dy, roll = act.bob_h * abs(np.sin(TAU * bt)), act.bob_roll * np.sin(np.pi * bt)
        return {"pos": (lay.obj_dx, dy, lay.obj_z), "sq": sq, "sx": 1 / np.sqrt(max(sq, MIN_SQUASH)), "s": grow * lay.obj_scale, "roll": roll,
                "yaw": lay.yaw_obj + lay.yaw_obj_swing * np.sin(f / self.plan.idle["obj"].yaw_period) + yaw}

    def _accel(self, which: str):
        pose = {"up": self.up_pose, "lo": self.lo_pose, "obj": self.obj_pose}[which]

        def y(g: int) -> float:
            p = pose(max(g, 0))
            return p["pos"][1] * ACCEL_Y + (p["sq"] - 1.0) * ACCEL_SQ + p["roll"] * ACCEL_ROLL

        def at(f: int) -> tuple[float, float]:
            return 0.0, y(f) - 2 * y(f - 1) + y(f - 2)
        return at

    # ── stages ──────────────────────────────────────────────────────────────
    def _stage_main(self, f: int) -> Stage:
        pl, g = self.plan, self.plan.camera_g
        s = dataclasses.replace(self.stage0)
        s.t = f / FPS
        lay = pl.layout
        kick = pulse(f % self.beat, g["accent_decay"])
        eye, target, fov, roll = cam_at(g, f, self.n, self.beat, kick)
        s.eye, s.target, s.fov, s.roll = tuple(eye), tuple(target), fov, roll
        l0 = self.stage0.lights
        s.lights = Lights(key_dir=(l0.key_dir[0] + lay.light_orbit * np.sin(s.t * lay.light_rate), *l0.key_dir[1:]), key_col=l0.key_col,
                          fill_col=l0.fill_col, sky=l0.sky, ground=l0.ground)
        return s

    def _stage_macro(self, f: int) -> Stage:
        m, pal = self.plan.macro, self.pal
        s = dataclasses.replace(self.stage0)
        tm = max(f - self.f_wipe, 0)
        s.t = f / FPS
        s.top, s.mid, s.bot = (tuple(k * c for c in pal[n]) for k, n in ((m.dark_top, "top"), (m.dark_mid, "mid"), (m.dark_bot, "bot")))
        s.glow = (self.stage0.glow[0], m.glow_y)
        s.floor = tuple(m.dark_floor * c for c in pal["floor"])
        s.floor2, s.floor_kind, s.reflectivity = s.floor, "plain", m.reflect
        l0 = self.stage0.lights
        s.lights = Lights(key_dir=(m.light_amp * np.sin(tm / m.light_period), l0.key_dir[1], l0.key_dir[2]), key_col=tuple(m.key_gain * c for c in l0.key_col),
                          fill_col=l0.fill_col, sky=l0.sky, ground=l0.ground)
        s.eye = (m.eye_x - m.eye_dx * tm, m.eye_y, m.eye_z - m.dolly * tm)
        s.target, s.fov, s.roll = (0.0, m.target_y, 0.0), m.fov, 0.0
        return s

    def _letter_item(self, body: LetterBody, pose: dict, rig: EyeRig, f: int) -> Placed | None:
        if pose["s"] <= 0.0:
            return None
        pupil, lid = rig.state(f)
        parts = [body.part, *eye_parts(self.tr, (body.eye_xy[0], body.eye_xy[1], body.eye_z), body.eye_radius, body.eye_radius * 2 * body.eye_style.gap_mul,
                                       body.eye_style, pupil, lid)]
        return Placed(parts, pose["pos"], yaw=pose["yaw"], scale_=pose["s"], squash=pose["sq"], roll=pose["roll"], sx=pose["sx"])

    def _object_item(self, pose: dict, f: int, scale_mul: float = 1.0, yaw_add: float = 0.0, pos=None) -> Placed | None:
        if pose["s"] <= 0.0:
            return None
        pupil, lid = self.rigs["obj"].state(f)
        b = self.built
        parts = [*self.obj_parts, *eye_parts(self.tr, b.eye_pos, b.eye_radius, b.eye_gap, b.eye_style, pupil, lid)]
        return Placed(parts, pos or pose["pos"], yaw=pose["yaw"] + yaw_add, scale_=pose["s"] * scale_mul, squash=pose["sq"], roll=pose["roll"], sx=pose["sx"])

    # ── frame ───────────────────────────────────────────────────────────────
    def render_nv12(self, f: int) -> np.ndarray:
        self._compose(f)
        return self.yuv.pack(self.out_tex)

    def render(self, f: int) -> np.ndarray:
        self._compose(f)
        self.out_fbo.read_into(self._buf, components=RGBA, alignment=1)
        return self._buf

    def _compose(self, f: int) -> None:
        tr, ga, gb, pl = self.tr, self.gl_a, self.gl_b, self.plan
        f = int(np.clip(f, 0, self.n - 1))
        wu = float(np.clip((f - self.f_wipe) / self.wipe_len, 0.0, 1.0))
        wt = bezier_ease(*pl.enter["wipe"].bez, wu)
        if wu < 1.0:
            items = [self._letter_item(self.up, self.up_pose(f), self.rigs["up"], f), self._letter_item(self.lo, self.lo_pose(f), self.rigs["lo"], f),
                     self._object_item(self.obj_pose(f), f)]
            st = self._stage_main(f)
            ga.begin((*st.bot, 1.0))
            stage_scene(tr, st, [i for i in items if i is not None])
            val, _ = enter_progress(pl.enter["cap"], f, self.f_hit["cap"], self.beat, FPS)
            if val > 0.0:
                lay = pl.layout
                w = lay.cap_w * val
                h = w / self.cap_aspect * (ga.W / ga.H)
                if h > CAP_MAX_H * val:                                          # a short caption is tall: keep it a text strip
                    w, h = w * CAP_MAX_H * val / h, CAP_MAX_H * val
                y = max(lay.cap_y + lay.cap_bob * np.sin(f / self.beat * TAU), CAP_FLOOR + h / 2)
                tr.draw_overlay(self.cap_tex, 0.0, y, w, h, 1.0, lay.cap_roll)
            ga.end()
        if wu > 0.0 and self.footage is not None:
            fr = self.footage.frame(max(f - self.f_wipe, 0))
            self.foot_tex.write(np.ascontiguousarray(fr[::-1]).tobytes())
            tr.composite(ga.tex, self.foot_tex, wt, pl.layout.wipe_kind, self.out_fbo, 0.0)
            return
        if wu > 0.0:
            mac = pl.macro
            tm = f - self.f_wipe
            pose = {"pos": (0.0, 0.0, 0.0), "sq": 1.0, "sx": 1.0, "s": 1.0, "roll": 0.0, "yaw": 0.0}
            it = self._object_item(pose, f, mac.scale * pl.layout.obj_scale, mac.yaw_mid + mac.yaw_swing * np.sin(tm / mac.swing_period), (0.0, 0.0, 0.0))
            st = self._stage_macro(f)
            gb.begin((*st.bot, 1.0))
            stage_scene(tr, st, [it])
            gb.end()
        tr.composite(ga.tex, gb.tex, wt, pl.layout.wipe_kind, self.out_fbo, 0.0)

    def release(self) -> None:
        for p in (self.up.part, self.lo.part):
            p.gpu.release()
        release_parts(self.obj_parts)
        self.cap_tex.release()
        if self.footage is not None:
            self.footage.close()
            self.foot_tex.release()
        self.yuv.release()
        self.out_fbo.release()
        self.out_tex.release()
