"""DanceStage: kids (and dancing letters) placed by formation and posed from the choreography plan.

Pure function of absolute time ``t`` (seconds) + the BeatMap: frame = round(t·fps) only at the very
end. Eye physics is stepped frame by frame and re-simulated from frame 0 on random access, so
rendering order never changes pixels (determinism contract).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from engine.compose import dance as D
from engine.compose import imaging as I  # noqa: N812
from engine.compose.cast import KidSpec
from engine.compose.dance import Phrase
from engine.compose.eyes import EyeState
from engine.compose.kidrender import KidActor, kid_height_bu, parts_for
from engine.compose.sprites import EyeBank
from engine.config import sub_rng
from engine.music.analysis import MusicMap

KID_H_FRAC = 0.42          # a standing kid's height as a fraction of frame height (front row)


@dataclass
class DanceStage:
    cast: list[KidSpec]
    phrases: list[Phrase]
    music: MusicMap
    W: int
    H: int
    eyes: EyeBank
    seed: int
    fps: int = 30
    floor: float = 0.84
    n_frames: int = 10**5
    amp_scale: float = 1.0
    entry: object = None                   # callable(kid, t) -> (dx_px, dy_px, visible, moving)
    freeze_from: float | None = None       # seconds: kids hold the freeze pose from here
    freeze_until: float | None = None
    global_dx: float = 0.0                 # whip-pan offset (px)
    formation_override: str | None = None  # e.g. 'circle'
    f_origin: int = 0                      # first frame of the owning scene: eye physics always starts here
    actors: list[KidActor] = field(init=False)

    def __post_init__(self) -> None:
        self.actors = [KidActor(k, self.eyes, sub_rng(self.seed, "kid", i), self.n_frames, self.fps)
                       for i, k in enumerate(self.cast)]
        self.bm = self.music.beatmap
        self._eye_last: dict[int, int] = {}
        self._bu = KID_H_FRAC * self.H / kid_height_bu(parts_for("kid").params)

    # ── per-kid placement ───────────────────────────────────────────────────
    def amp(self, t: float) -> float:
        e = float(self.music.energy_at(t))
        return float(np.clip(0.68 + 0.78 * e, 0.62, 1.5)) * self.amp_scale

    def place(self, kid: int, t: float, formation: str | None = None) -> tuple[float, float, float, float]:
        """(x px, floor y px, px_per_bu, slide speed)"""
        n = len(self.cast)
        if formation is not None:
            xf, depth, sc = D.formation(formation, n, t)[kid]
            speed = 0.0
        else:
            xf, depth, sc, speed = D.formation_pos(self.phrases, kid, n, self.bm, t)
        fy = (self.floor - 0.045 * depth) * self.H
        return xf * self.W, fy, self._bu * sc, speed

    def pose(self, kid: int, t: float, speed: float) -> D.Pose:
        base = D.pose_at(self.phrases, kid, self.bm, t, self.amp(t)) if self.phrases else D.Pose()
        if speed > 0.25:                                   # sliding to a new spot: jog legs on the beat
            jog = D.MOVES["jog"].fn(float(self.bm.beat_pos(t)) + 0.13 * kid, 0.8)
            w = min(speed, 1.0)
            return D.lerp_pose(base, D.Pose(dy=jog.dy, hip=jog.hip, knee=jog.knee, torso=base.torso,
                                            shoulder=jog.shoulder, elbow=jog.elbow, squash=jog.squash), w)
        return base

    # ── eyes (stateful physics, deterministic) ──────────────────────────────
    def _eye_state(self, kid: int, f: int, joints_fn, singing: int, vis: bool = True) -> EyeState:
        actor = self.actors[kid]
        out = None
        last = self._eye_last.get(kid, self.f_origin - 1)
        if f <= last:                                       # same/earlier frame requested: pure function → re-simulate
            actor.rig().reset()
            last = self.f_origin - 1
            self._eye_last[kid] = last
        for g in range(last + 1, f + 1):
            t = g / self.fps
            j0 = joints_fn(t)
            j1 = joints_fn(t - 1 / self.fps)
            j2 = joints_fn(t - 2 / self.fps)
            ax = j0["head"][0] - 2 * j1["head"][0] + j2["head"][0]
            ay = j0["head"][1] - 2 * j1["head"][1] + j2["head"][1]
            rig = actor.rig()
            if rig.last_frame >= g:
                rig.reset()
            while max(rig.last_frame + 1, self.f_origin) < g:   # catch up from the scene origin (never past g-1)
                rig.step(max(rig.last_frame + 1, self.f_origin), None, (0, 0), visible=False)
            out = rig.step(g, None, (ax, ay), singing=singing, visible=vis)
        self._eye_last[kid] = f
        return out

    def draw(self, canvas: np.ndarray, t: float, order_by_depth: bool = True, visible: list[bool] | None = None,
             opacity: float = 1.0) -> list[dict]:
        f = int(round(t * self.fps))
        n = len(self.cast)
        items = []
        for k in range(n):
            if visible is not None and not visible[k]:
                continue
            x, fy, bu, speed = self.place(k, t, self.formation_override)
            if self.entry is not None:
                ex, ey, vis, moving = self.entry(k, t)
                if not vis:
                    continue
                x, fy = x + ex, fy + ey
                if moving:
                    speed = max(speed, 1.0)
            items.append((fy, k, x + self.global_dx, bu, speed))
        if order_by_depth:
            items.sort(key=lambda it: it[0])                # smaller y (further back) first
        info = []
        sing = self.music.sing_level(t)                      # mouths follow the sung words
        for fy, k, x, bu, speed in items:
            pose = self.pose(k, t, speed)
            if self.freeze_from is not None and t >= self.freeze_from and (
                    self.freeze_until is None or t < self.freeze_until):
                w = min((t - self.freeze_from) / 0.20, 1.0)
                pose = D.lerp_pose(pose, D.FREEZE_POSES[k % len(D.FREEZE_POSES)], w * w * (3 - 2 * w))

            def joints(tt, k=k, x=x, fy=fy, bu=bu, speed=speed):
                p = self.pose(k, tt, speed)
                sk_, _kp = self.actors[k].skeleton(bu)
                return sk_.fk(p, (x, sk_.standing_pelvis_y(fy)))

            st = self._eye_state(k, f, joints, sing)
            j = self.actors[k].draw(canvas, pose, x, fy, bu, st, opacity=opacity)
            info.append({"kid": k, "joints": j, "x": x, "floor": fy, "pose": pose})
        return info


def make_stage(cast, rng_seed: int, music: MusicMap, t0: float, t1: float, W: int, H: int, eyes: EyeBank,
               n_frames: int, formations=D.PLAN_FORMATIONS, **kw) -> DanceStage:
    rng = sub_rng(rng_seed, "choreo")
    phrases = D.plan_choreography(rng, len(cast), music.beatmap, t0, t1, music.energy_at, formations=formations, **kw)
    return DanceStage(cast, phrases, music, W, H, eyes, rng_seed, n_frames=n_frames)


__all__ = ["DanceStage", "make_stage", "math", "I"]
