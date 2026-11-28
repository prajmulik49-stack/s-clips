"""Dance engine (spec 15.2, rebuilt for v3): no hand-written move library. A *move* is a bundle of sampled oscillators over the pose
channels (channel, side mode, amplitude, frequency in cycles per beat, phase, bias, waveform), so every video draws its own moves.
The choreography planner picks a move per bar (never the same twice in a row), unison on accents / canon otherwise (per-kid offsets
well under a fifth of a beat), changes formation on downbeats, and scales amplitudes by the song's energy envelope. Every motion is
a function of the continuous beat position, so it follows tempo drift."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.core.consts import MOVE_BEATS, POSE_LIMITS, TAU, UNISON_OFFSET_SCALE
from engine.core.params import P, build_context
from engine.core.seedtree import Node
from engine.core.variation import ParamLog
from engine.music.beatmap import BeatMap

PAIRED = ("sh_x", "sh_z", "el", "hip_x", "hip_z", "kn")
SINGLE = ("hop", "sway", "yaw", "lean", "twist", "tilt", "nod", "turn", "htilt")
WAVES = ["sin", "abs", "tri", "smooth"]
FORMATIONS = ["line", "v", "arc", "two_rows", "cluster", "circle", "stagger"]


@dataclass
class Osc:
    channel: str
    mode: str                # both | alt | l | r  (paired channels only)
    amp: float
    freq: float              # cycles per beat
    phase: float             # turns
    bias: float
    wave: str


@dataclass
class Move:
    oscs: list[Osc]
    crouch: float            # constant knee bend (deg) under the whole move


def _wave(kind: str, x: np.ndarray | float):
    s = np.sin(TAU * x)
    if kind == "sin":
        return s
    if kind == "abs":
        return 2.0 * np.abs(s) - 1.0
    if kind == "tri":
        return 2.0 / np.pi * np.arcsin(s)
    return s * np.abs(s)                                # "smooth": dwells at the extremes


def draw_move(key: str) -> Move:
    n = P((5, 9), f"{key}.n", integer=True)
    oscs: list[Osc] = []
    for i in range(n):
        ch = P(list(PAIRED * 2 + SINGLE), f"{key}.ch{i}")
        mode = P(["both", "alt", "alt", "l", "r"], f"{key}.mode{i}") if ch in PAIRED else "both"
        freq = P([0.5, 1.0, 1.0, 2.0], f"{key}.f{i}")
        if ch == "hop":
            amp = P((0.04, 0.14), f"{key}.a{i}")
        elif ch == "sway":
            amp = P((0.02, 0.09), f"{key}.a{i}")
        elif ch in ("sh_x", "sh_z"):
            amp = P((35.0, 85.0), f"{key}.a{i}")
        elif ch in ("el", "kn", "hip_x"):
            amp = P((15.0, 50.0), f"{key}.a{i}")
        elif ch == "hip_z":
            amp = P((6.0, 22.0), f"{key}.a{i}")
        else:
            amp = P((6.0, 28.0), f"{key}.a{i}")
        bias = amp * P((0.0, 0.8), f"{key}.b{i}") if ch in ("sh_x", "sh_z", "el", "kn", "hip_x") else 0.0
        oscs.append(Osc(ch, mode, amp, freq, P((0.0, 1.0), f"{key}.ph{i}"), bias, P(WAVES, f"{key}.w{i}")))
    return Move(oscs, P((6.0, 24.0), f"{key}.crouch"))


def evaluate(move: Move, beat: float, gain: float, offset: float = 0.0) -> dict:
    """Pose dict (channels per side) for ``move`` at continuous beat position ``beat`` (+ the kid's beat ``offset``)."""
    b = beat + offset
    p: dict = {"kn_l": move.crouch, "kn_r": move.crouch}
    for o in move.oscs:
        v = (o.bias + o.amp * _wave(o.wave, o.freq * b + o.phase)) * gain
        if o.channel in PAIRED:
            for side in ("l", "r"):
                if o.mode == "alt" and side == "r":
                    vs = (o.bias + o.amp * _wave(o.wave, o.freq * b + o.phase + 0.5)) * gain
                elif o.mode in ("l", "r") and o.mode != side:
                    continue
                else:
                    vs = v
                k = f"{o.channel}_{side}"
                p[k] = p.get(k, 0.0) + float(vs)
        else:
            p[o.channel] = p.get(o.channel, 0.0) + float(v)
    for k in list(p):                                # summed oscillators stay inside the kid's joint limits
        lo, hi = POSE_LIMITS[k[:-2] if k[-2:] in ("_l", "_r") else k]
        p[k] = min(max(p[k], lo), hi)
    return p


def blend(a: dict, b: dict, w: float) -> dict:
    return {k: (1 - w) * a.get(k, 0.0) + w * b.get(k, 0.0) for k in set(a) | set(b)}


# ───────────────────────── formations ─────────────────────────
def formation(kind: str, n: int, key: str) -> list[tuple[float, float, float]]:
    """(x, z, yaw_deg) per kid; the sampled spacing/curvature make every formation different."""
    sp = P((0.55, 0.85), f"{key}.sp")
    xs = (np.arange(n) - (n - 1) / 2) * sp
    if kind == "line":
        z = np.full(n, P((-0.1, 0.1), f"{key}.z"))
        yaw = -xs * P((0.0, 6.0), f"{key}.yaw")
    elif kind == "v":
        depth = P((0.15, 0.35), f"{key}.d")
        z = -np.abs(xs) * depth
        yaw = -xs * P((4.0, 12.0), f"{key}.yaw")
    elif kind == "arc":
        depth = P((0.08, 0.2), f"{key}.d")
        z = (xs ** 2) * depth - depth
        yaw = -xs * P((6.0, 14.0), f"{key}.yaw")
    elif kind == "two_rows":
        row = np.arange(n) % 2
        xs = (np.arange(n) // 2 - (n // 2 - 1) / 2) * sp * P((1.1, 1.4), f"{key}.wide") + row * sp * 0.5
        z = -row * P((0.5, 0.8), f"{key}.rowgap")
        yaw = np.zeros(n)
    elif kind == "cluster":
        a = np.arange(n) * TAU / max(n, 1) + P((0.0, 1.0), f"{key}.rot") * TAU
        rad = P((0.35, 0.6), f"{key}.rad")
        xs, z = np.cos(a) * rad * P((1.3, 1.8), f"{key}.sx"), np.sin(a) * rad * P((0.6, 0.8), f"{key}.sz")
        yaw = np.zeros(n)
    elif kind == "circle":
        a = np.arange(n) * TAU / max(n, 1) + P((0.0, 1.0), f"{key}.rot") * TAU
        rad = P((0.7, 1.1), f"{key}.rad")
        xs, z = np.sin(a) * rad * P((1.4, 1.9), f"{key}.sx"), np.cos(a) * rad - rad
        yaw = np.degrees(a) * 0.5
    else:                                             # stagger
        z = np.where(np.arange(n) % 2 == 0, 0.0, -P((0.3, 0.6), f"{key}.step"))
        yaw = np.zeros(n)
    xs = np.asarray(xs, dtype=np.float64)
    xs = xs - xs.mean()                                   # every formation is centred on the stage
    return [(float(x), float(zz), float(y)) for x, zz, y in zip(xs, z, yaw, strict=True)]


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@dataclass
class BarPlan:
    move: int
    unison: bool
    formation: int


@dataclass
class Choreo:
    """Everything sampled for one dance segment, evaluated as a pure function of time."""
    bm: BeatMap
    energy_at: callable
    moves: list[Move]
    forms: list[list[tuple[float, float, float]]]
    bars: dict[int, BarPlan]
    offsets: list[float]
    gain_lo: float
    gain_hi: float
    blend_beats: float
    kids: int
    first_bar: int = 0
    memo: dict = field(default_factory=dict)

    def bar_plan(self, bar: int) -> BarPlan:
        return self.bars[int(np.clip(bar, min(self.bars), max(self.bars)))]

    def pose(self, kid: int, t: float) -> tuple[dict, tuple[float, float, float]]:
        bm = self.bm
        bp = float(bm.beat_pos(t))
        bar = int(np.floor(float(bm.bar_pos(t))))
        plan = self.bar_plan(bar)
        into = (float(bm.bar_pos(t)) - bar) * bm.beats_per_bar              # beats since the downbeat
        gain = self.gain_lo + (self.gain_hi - self.gain_lo) * float(np.clip(self.energy_at(t), 0.0, 1.0))
        off = self.offsets[kid] * (UNISON_OFFSET_SCALE if plan.unison else 1.0)
        cur = evaluate(self.moves[plan.move], bp, gain, off)
        if into < self.blend_beats:                                           # crossfade from the previous bar's move
            prev = self.bar_plan(bar - 1)
            w = smooth(into / self.blend_beats)
            cur = blend(evaluate(self.moves[prev.move], bp, gain, self.offsets[kid] * (UNISON_OFFSET_SCALE if prev.unison else 1.0)), cur, w)
        # formation glide on the downbeat where the formation changes
        prev_f = self.bar_plan(bar - 1).formation
        f_now = self.forms[plan.formation][kid]
        if prev_f != plan.formation and into < MOVE_BEATS:
            f_prev = self.forms[prev_f][kid]
            w = smooth(into / MOVE_BEATS)
            f_now = tuple((1 - w) * a + w * b for a, b in zip(f_prev, f_now, strict=True))
        return cur, f_now


def plan_choreo(bm: BeatMap, energy_at, t0: float, t1: float, n_kids: int, node: Node, log: ParamLog | None = None) -> Choreo:
    with build_context(node, log):
        n_moves = P((5, 8), "n_moves", integer=True)
        moves = [draw_move(f"move{i}") for i in range(n_moves)]
        n_forms = P((3, 5), "n_forms", integer=True)
        kinds = [P(FORMATIONS, f"fkind{i}") for i in range(n_forms)]
        forms = [formation(k, n_kids, f"form{i}") for i, k in enumerate(kinds)]
        offsets = [P((-0.15, 0.15), f"off{i}") for i in range(n_kids)]
        gain_lo, gain_hi = P((0.8, 1.0), "gain.lo"), P((1.2, 1.6), "gain.hi")
        blend_beats = P((0.25, 0.5), "blend")
        b0, b1 = int(np.floor(float(bm.bar_pos(t0)))) - 1, int(np.ceil(float(bm.bar_pos(t1)))) + 1
        bars: dict[int, BarPlan] = {}
        prev_move, cur_form, hold = -1, 0, 0
        for b in range(b0, b1 + 1):
            e = float(np.clip(energy_at(float(bm.bar_time(b))), 0.0, 1.0)) if bm.bar_time(b) >= 0 else 0.0
            mv = P((0, n_moves - 1), f"bar{b}.move", integer=True)
            if mv == prev_move:
                mv = (mv + P((1, max(n_moves - 1, 1)), f"bar{b}.shift", integer=True)) % n_moves
            uni = P((0.0, 1.0), f"bar{b}.uni") < P((0.2, 0.4), f"bar{b}.uni.base") + P((0.3, 0.5), f"bar{b}.uni.k") * e
            if hold <= 0:
                cur_form = (cur_form + P((1, max(n_forms - 1, 1)), f"bar{b}.fshift", integer=True)) % n_forms if bars else 0
                hold = P((2, 4), f"bar{b}.hold", integer=True)
            hold -= 1
            bars[b] = BarPlan(mv, bool(uni), cur_form)
            prev_move = mv
    return Choreo(bm, energy_at, moves, forms, bars, offsets, gain_lo, gain_hi, blend_beats, n_kids, b0)


__all__ = ["Choreo", "Move", "Osc", "draw_move", "evaluate", "formation", "plan_choreo"]
