"""Letter parade (spec §1.1 4.32–12.88 s, §5.2 Parade): each letter drops in at x = 0.25 W, holds 3 f
after landing, travels to 1.15 W over 24 f at constant speed; the next letter is released every
2 beats so motions overlap but never land on the same frame (2-beat stagger).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from engine.audio.sfx import SfxEvent
from engine.compose import anim as A
from engine.compose import imaging as I  # noqa: N812
from engine.compose.block import EYE_D, Assets, BeatClock
from engine.compose.eyes import EyeRig
from engine.compose.stage import Bokeh, Camera
from engine.config import ROOT, sub_rng


@dataclass
class ParadeSpec:
    letters: str = "ABCDEF"
    font: str = "nunito"
    colors: tuple[str, ...] = ("#e01b1b", "#22d622", "#3030e8", "#e01b9a", "#e01b1b", "#e01b1b")
    background: str = "sky_blue"
    seed: int = 3
    lead_in_beats: float = 0.5
    cameo: tuple[str, int] | None = ("e_elephant", 5)  # inserted before letter #5 (ref: before F)


class ParadeScene:
    def __init__(self, spec: ParadeSpec, assets: Assets, clock: BeatClock):
        self.s, self.a, self.clock, self.L = spec, assets, clock, assets.layout
        self.W, self.H, self.fps = self.L.W, self.L.H, clock.fps
        self.bg = assets.background(spec.background)
        self.items: list[tuple[str, str, int]] = []      # (kind, key, colour index)
        for i, ch in enumerate(spec.letters):
            if spec.cameo and i == spec.cameo[1] and (
                    ROOT / "assets/objects" / spec.cameo[0] / "meta.json").exists():
                self.items.append(("obj", spec.cameo[0], 0))
            self.items.append(("letter", ch, i))
        self.release = [clock.f(spec.lead_in_beats + A.PARADE_RELEASE_BEATS * i)
                        for i in range(len(self.items))]
        tail = A.DROP_FRAMES + A.PARADE_HOLD + A.PARADE_TRAVEL + 6
        self.N = self.release[-1] + tail
        self.eye_d = EYE_D * self.L.cap_px
        self.rigs = [EyeRig(assets.eyes, self.eye_d, sub_rng(spec.seed, "parade", key), self.fps,
                            self.N, face_pop_start=r + A.DROP_FRAMES + 2, blocked=[(r, r + 12)])
                     if kind == "letter" else None
                     for (kind, key, _), r in zip(self.items, self.release, strict=True)]
        self.obj_banks = {key: assets.obj(key, 0.55) for kind, key, _ in self.items if kind == "obj"}
        self.bokeh = Bokeh.make(sub_rng(spec.seed, "bokeh"), self.W, self.H)
        self.vig = I.vignette_mask(self.W, self.H, 0.10)
        self._shadow: dict = {}
        self.signs = (1.0, -1.0)

    def pose(self, i: int, f: int) -> A.Pose | None:
        r = self.release[i]
        x = A.parade_x(f, r, self.W)
        if x is None:
            return None
        base = A.drop_in(f, r, 0.25 * self.W, self.L.floor_y, self.H)
        if base is None:
            return None
        t0 = r + A.DROP_FRAMES + A.PARADE_HOLD
        if f >= t0:                              # travelling: constant speed, slight lean + hop arc
            u = min((f - t0) / A.PARADE_TRAVEL, 1.0)
            dy = -0.045 * self.H * 4 * u * (1 - u)          # exits curve slightly upward (arcs)
            base = replace(base, rot=base.rot + 4.0 * u, y=base.y + dy, height=-dy, airborne=dy < -2)
        if f > t0 + A.PARADE_TRAVEL:
            return None
        return replace(base, x=x)

    def _eye(self, i: int, f: int):
        rig = self.rigs[i]
        if rig is None:
            return None
        if rig.last_frame >= f:
            rig.reset()
        st = None
        for g in range(rig.last_frame + 1, f + 1):
            p0, p1, p2 = self.pose(i, g), self.pose(i, g - 1), self.pose(i, g - 2)
            if p0 is None:
                st = rig.step(g, None, (0, 0), visible=False)
                continue
            ax = ay = 0.0
            if p1 is not None and p2 is not None:
                ax, ay = p0.x - 2 * p1.x + p2.x, p0.y - 2 * p1.y + p2.y
            st = rig.step(g, (1.0, 0.0), (ax, ay))          # watch where the parade is heading
        return st

    def camera(self, f: int) -> Camera:
        cam = Camera(self.W, self.H, zoom=1.0 + 0.02 * f / max(self.N, 1))
        sx = sy = 0.0
        for r in self.release:
            dx, dy = A.shake_offset(f, A.land_frame(r), self.signs, amp=2.0)
            sx += dx
            sy += dy
        cam.shake = (sx * self.W / 1920, sy * self.H / 1080)
        return cam

    def render(self, f: int) -> np.ndarray:
        cam = self.camera(f)
        canvas = self.bg.frame(cam, drift_px=-0.35 * f)
        self.bokeh.draw(canvas, f, self.fps, self.clock.frames_per_beat, cam)
        Mc = cam.matrix()
        floor_s = cam.pt(0, self.L.floor_y)[1]
        items = []
        for i, (kind, key, ci) in enumerate(self.items):
            p = self.pose(i, f)
            if p is None:
                continue
            if kind == "letter":
                sp = self.a.letters.get(self.s.font, key, self.s.colors[ci % len(self.s.colors)])
            else:
                sp = self.obj_banks[key].frame(0)
            items.append((i, p, sp, I.compose(Mc, I.affine(sp.origin, (p.x, p.y), p.sx, p.sy, p.rot))))
        for i, p, sp, M in items:                                           # shadows
            key = (i, id(sp.img))
            if key not in self._shadow:
                self._shadow[key] = I.contact_shadow(sp.img, origin_y=sp.origin[1])
            sh, ay = self._shadow[key]
            h = min(max(p.height, 0) / (0.3 * self.H), 1.0)
            M0 = I.affine((sh.shape[1] / 2, ay), (p.x, self.L.floor_y + 0.002 * self.H), p.sx, 1.0)
            I.draw(canvas, sh, I.compose(Mc, M0), opacity=1 - A.E.smoothstep(h))
        for i, p, sp, M in items:                                           # reflections
            if p.y < -0.2 * self.H:
                continue
            F = np.array([[1, 0, 0], [0, -1, 2 * floor_s]], np.float64)
            I.draw(canvas, I.reflection_sprite(sp.img, 1.5), I.compose(F, M), opacity=0.24,
                   fade=(floor_s, 0.42 * self.L.cap_px * cam.zoom))
        for i, p, sp, M in items:
            I.draw(canvas, sp.img, M, blur_x=int(max(abs(p.x - 0.25 * self.W) * 0.02, 0)) if
                   f >= self.release[i] + A.DROP_FRAMES + A.PARADE_HOLD else 0)
        for i, p, sp, M in items:                                           # eyes last
            st = self._eye(i, f)
            if st is not None:
                self.rigs[i].draw(canvas, st, M, sp.head)
        I.apply_bloom(canvas, 244, 0.10)
        I.apply_vignette(canvas, self.vig)
        return canvas

    def sfx_events(self) -> list[SfxEvent]:
        ev = []
        for i, r in enumerate(self.release):
            ev.append(SfxEvent(r / self.fps, "whoosh", 0.7))
            ev.append(SfxEvent(A.land_frame(r) / self.fps, "boing", 1.0, [0, 2, 4, 5, 7, 9][i % 6]))
            if self.items[i][0] == "obj":
                ev.append(SfxEvent((r + A.DROP_FRAMES) / self.fps, "pop", 0.8))
            ev.append(SfxEvent((r + A.DROP_FRAMES + A.PARADE_HOLD) / self.fps, "whoosh", 0.5))
        return ev


__all__ = ["ParadeScene", "ParadeSpec", "math"]
