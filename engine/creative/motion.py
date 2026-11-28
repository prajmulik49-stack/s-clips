"""Motion genome (spec v3 section 0): every motion has sampled amplitude, beat-quantised duration, delay, anticipation, overshoot,
spring stiffness, damping and easing control points. No two entities in a video share motion parameters (each draws its own style
from its own seed-tree node). Beat alignment is a constraint (the hit lands on the planned beat); the shape between beats varies.
"""
from __future__ import annotations

from dataclasses import dataclass

from engine.core.consts import BEAT_Q, DIP_NORM, LONG_Q, RING_SCALE, SHORT_Q, TAU
from engine.core.curves import bezier_ease, spring_osc, spring_ring
from engine.core.params import P
from engine.unique.genome import Spec


@dataclass
class EnterStyle:
    """A one-shot entrance (drop-in, pop, grow, caption pop)."""
    dur_q: int            # duration in quarter-beats
    delay_q: int          # quarter-beats of hold before the move starts
    anticip: float        # fraction of the move spent pulling back first
    anticip_amp: float
    overshoot: float
    stiffness: float
    damping: float
    squash: float
    stretch: float
    bez: tuple[float, float, float, float]
    amp: float

    def frames(self, beat_f: float) -> tuple[int, int]:
        return max(int(round(self.dur_q * BEAT_Q * beat_f)), 2), int(round(self.delay_q * BEAT_Q * beat_f))


@dataclass
class IdleStyle:
    """Continuous motion between hits: sway, bob, yaw wobble, and the on-beat squash pulse."""
    roll_amp: float
    roll_beats: float
    roll_phase: float
    bob_amp: float
    yaw_base: float
    yaw_wobble: float
    yaw_period: float
    kick_squash: float
    kick_stretch: float
    kick_decay: float


@dataclass
class ActionStyle:
    """The object's own dance (hop / sway / spin / wiggle / walk_bob), each with sampled amplitude and rate."""
    kind: str
    hop_h: float
    hop_squash: float
    sway_amp: float
    sway_beats: float
    spin_beats: float
    wiggle_amp: float
    wiggle_rate: float
    bob_h: float
    bob_roll: float


def draw_enter(key: str, kind: str) -> EnterStyle:
    longest = LONG_Q if kind in ("drop", "grow") else SHORT_Q
    return EnterStyle(
        dur_q=P((1, longest), f"{key}.dur", integer=True), delay_q=P((0, 3), f"{key}.delay", integer=True),
        anticip=P((0.0, 0.3), f"{key}.antic"), anticip_amp=P((0.04, 0.2), f"{key}.antamp"), overshoot=P((0.05, 0.5), f"{key}.over"),
        stiffness=P((60.0, 190.0), f"{key}.k"), damping=P((5.0, 17.0), f"{key}.c"), squash=P((0.08, 0.42), f"{key}.sq"),
        stretch=P((0.04, 0.2), f"{key}.st"), bez=(P((0.1, 0.5), f"{key}.x1"), P((0.0, 0.4), f"{key}.y1"), P((0.5, 0.9), f"{key}.x2"), P((0.8, 1.25), f"{key}.y2")),
        amp=P((0.85, 1.25), f"{key}.amp"))


def draw_idle(key: str) -> IdleStyle:
    return IdleStyle(roll_amp=P((1.0, 5.5), f"{key}.roll"), roll_beats=P((1.0, 4.0), f"{key}.rollb"), roll_phase=P((0.0, TAU), f"{key}.rollp"),
                     bob_amp=P((0.0, 0.05), f"{key}.bob"), yaw_base=P((8.0, 24.0), f"{key}.yaw"), yaw_wobble=P((2.0, 9.0), f"{key}.yaww"),
                     yaw_period=P((14.0, 30.0), f"{key}.yawp"), kick_squash=P((0.02, 0.1), f"{key}.ksq"), kick_stretch=P((0.01, 0.05), f"{key}.kst"),
                     kick_decay=P((2.5, 6.5), f"{key}.kdec"))


def draw_action(key: str, kind: str) -> ActionStyle:
    return ActionStyle(kind=kind, hop_h=P((0.08, 0.26), f"{key}.hoph"), hop_squash=P((0.05, 0.3), f"{key}.hopsq"), sway_amp=P((4.0, 11.0), f"{key}.swayA"),
                       sway_beats=P((1.0, 3.0), f"{key}.swayB"), spin_beats=P((2.0, 6.0), f"{key}.spinB"), wiggle_amp=P((4.0, 12.0), f"{key}.wigA"),
                       wiggle_rate=P((1.0, 3.0), f"{key}.wigR"), bob_h=P((0.02, 0.08), f"{key}.bobh"), bob_roll=P((2.0, 7.0), f"{key}.bobr"))


def enter_progress(style: EnterStyle, f: float, f_hit: int, beat_f: float, fps: int) -> tuple[float, float]:
    """(value, settle) at frame f for an entrance that LANDS on ``f_hit``: value goes 0 -> 1 (with anticipation dip and
    post-hit overshoot ring), settle is the impact oscillation 1 -> 0 used for squash and stretch."""
    dur, delay = style.frames(beat_f)
    start = f_hit - dur - delay
    if f < start:
        return 0.0, 0.0
    if f < f_hit:
        u = (f - start) / max(dur, 1)
        main = bezier_ease(*style.bez, min(u, 1.0))
        dip = -style.anticip_amp * (u / style.anticip) * (1 - u / style.anticip) * DIP_NORM if style.anticip > 0 and u < style.anticip else 0.0
        return main + dip, 0.0
    t = (f - f_hit) / fps
    return 1.0 + style.overshoot * RING_SCALE * spring_ring(t, style.stiffness, style.damping), spring_osc(t, style.stiffness, style.damping)


def enter_start(style: EnterStyle, f_hit: int, beat_f: float) -> int:
    dur, delay = style.frames(beat_f)
    return f_hit - dur - delay


# ───────────────────────── motion genome (selected by maximin, one per entity) ─────────────────────────
MOTION_SPEC = Spec([
    P((1, LONG_Q), "dur_q", integer=True), P((0, 3), "delay_q", integer=True, w=0.6), P((0.0, 0.3), "anticip"), P((0.04, 0.2), "anticip_amp", w=0.6),
    P((0.05, 0.5), "overshoot"), P((60.0, 190.0), "stiffness"), P((5.0, 17.0), "damping"), P((0.08, 0.42), "squash"), P((0.04, 0.2), "stretch", w=0.6),
    P((0.1, 0.5), "bez_x1", w=0.6), P((0.0, 0.4), "bez_y1", w=0.6), P((0.5, 0.9), "bez_x2", w=0.6), P((0.8, 1.25), "bez_y2", w=0.6), P((0.85, 1.25), "amp", w=0.6),
    P((1.0, 5.5), "roll_amp"), P((1.0, 4.0), "roll_beats", w=0.6), P((0.0, TAU), "roll_phase", w=0.4), P((0.0, 0.05), "bob_amp", w=0.6),
    P((8.0, 24.0), "yaw_base"), P((2.0, 9.0), "yaw_wobble", w=0.6), P((14.0, 30.0), "yaw_period", w=0.5), P((0.02, 0.1), "kick_squash"),
    P((0.01, 0.05), "kick_stretch", w=0.5), P((2.5, 6.5), "kick_decay"),
    P(["hop", "sway", "spin", "wiggle", "walk_bob"], "action"), P((0.08, 0.26), "hop_h", w=0.6), P((0.05, 0.3), "hop_squash", w=0.6),
    P((4.0, 11.0), "sway_amp", w=0.6), P((1.0, 3.0), "sway_beats", w=0.5), P((2.0, 6.0), "spin_beats", w=0.5), P((4.0, 12.0), "wiggle_amp", w=0.6),
    P((1.0, 3.0), "wiggle_rate", w=0.5), P((0.02, 0.08), "bob_h", w=0.6), P((2.0, 7.0), "bob_roll", w=0.5),
])


def styles_from_genome(g: dict) -> tuple[EnterStyle, IdleStyle, ActionStyle]:
    enter = EnterStyle(dur_q=int(g["dur_q"]), delay_q=int(g["delay_q"]), anticip=g["anticip"], anticip_amp=g["anticip_amp"], overshoot=g["overshoot"],
                       stiffness=g["stiffness"], damping=g["damping"], squash=g["squash"], stretch=g["stretch"],
                       bez=(g["bez_x1"], g["bez_y1"], g["bez_x2"], g["bez_y2"]), amp=g["amp"])
    idle = IdleStyle(roll_amp=g["roll_amp"], roll_beats=g["roll_beats"], roll_phase=g["roll_phase"], bob_amp=g["bob_amp"], yaw_base=g["yaw_base"],
                     yaw_wobble=g["yaw_wobble"], yaw_period=g["yaw_period"], kick_squash=g["kick_squash"], kick_stretch=g["kick_stretch"],
                     kick_decay=g["kick_decay"])
    act = ActionStyle(kind=g["action"], hop_h=g["hop_h"], hop_squash=g["hop_squash"], sway_amp=g["sway_amp"], sway_beats=g["sway_beats"],
                      spin_beats=g["spin_beats"], wiggle_amp=g["wiggle_amp"], wiggle_rate=g["wiggle_rate"], bob_h=g["bob_h"], bob_roll=g["bob_roll"])
    return enter, idle, act
