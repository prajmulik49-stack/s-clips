"""Dance engine, pure maths (derived spec §15.2): pose, FK skeleton, move library, formations, planner.

Everything is a function of *beat position* (BeatMap.beat_pos), never of seconds on a fixed grid, so
dancing follows the song through tempo drift. No drawing here — see engine/compose/kidrender.py.

Conventions: screen y points DOWN. Limb angles are in degrees, 0 = hanging straight down,
+90 = pointing to screen-right (+x), 180 = straight up. Side index 0 = screen-right, 1 = screen-left.
Pose dx/dy are in body units (BU, ~ the 'kid' parts scale); dy < 0 means up.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from engine.compose.easing import smoothstep
from engine.music.beatmap import BeatMap

TAU = math.tau


# ───────────────────────── pose + skeleton ─────────────────────────
@dataclass(frozen=True)
class Pose:
    dx: float = 0.0
    dy: float = 0.0
    squash: float = 0.0          # >0: squashed (landing), <0: stretched
    turn: float = 0.0            # body yaw in degrees (spin): x-extent scales with cos(turn)
    torso: float = 0.0           # lean, degrees (+ = toward screen-right)
    head: float = 0.0
    shoulder: tuple[float, float] = (0.0, 0.0)
    elbow: tuple[float, float] = (0.0, 0.0)
    hip: tuple[float, float] = (0.0, 0.0)
    knee: tuple[float, float] = (0.0, 0.0)

    def as_vector(self) -> list[float]:
        return [self.dx, self.dy, self.squash, self.turn, self.torso, self.head, *self.shoulder,
                *self.elbow, *self.hip, *self.knee]

    @staticmethod
    def from_vector(v) -> Pose:
        return Pose(v[0], v[1], v[2], v[3], v[4], v[5], (v[6], v[7]), (v[8], v[9]), (v[10], v[11]),
                    (v[12], v[13]))


def lerp_pose(a: Pose, b: Pose, w: float) -> Pose:
    va, vb = np.array(a.as_vector()), np.array(b.as_vector())
    return Pose.from_vector((va + (vb - va) * w).tolist())


def _dir(a_deg: float) -> tuple[float, float]:
    a = math.radians(a_deg)
    return math.sin(a), math.cos(a)           # (x, y) in screen coords; 0° = down


class Skeleton:
    """2-D joint hierarchy. ``params`` come from the toy-kid proportion (BU); ``px_per_bu`` scales to pixels."""

    def __init__(self, params: dict, px_per_bu: float):
        self.p = params
        self.s = px_per_bu
        self.shoe_drop = params["leg"][2] * 1.0

    def standing_pelvis_y(self, floor_y: float) -> float:
        lt, ls, _ = self.p["leg"]
        return floor_y - (lt + ls + self.shoe_drop) * self.s

    @property
    def height_px(self) -> float:
        lt, ls, _ = self.p["leg"]
        return (lt + ls + self.shoe_drop + self.p["th"] + 2 * self.p["head"]) * self.s

    def fk(self, pose: Pose, root: tuple[float, float]) -> dict:
        s = self.s
        P = self.p
        rx, ry = root[0] + pose.dx * s, root[1] + pose.dy * s
        pelvis = (rx, ry)
        tw, th = P["tw"], P["th"]
        cx = max(abs(math.cos(math.radians(pose.turn))), 0.12) * (1 if math.cos(math.radians(pose.turn)) >= 0 else -1)

        def torso_pt(x, up):                       # point in the torso frame (x right, up positive)
            a = math.radians(pose.torso)
            ca, sa = math.cos(a), math.sin(a)
            return (rx + (x * ca + up * sa) * s, ry + (x * sa - up * ca) * s)

        neck = torso_pt(0.0, th)
        ha = pose.torso + pose.head
        hd = _dir(ha + 180.0)                       # head centre sits 'up' from the neck
        head_c = (neck[0] + hd[0] * P["head"] * s, neck[1] + hd[1] * P["head"] * s)
        out: dict = {"pelvis": pelvis, "neck": neck, "head": head_c, "shoulder": [], "elbow": [], "hand": [],
                     "hip": [], "knee": [], "foot": [], "turn_cx": cx,
                     "ang": {"torso": pose.torso, "head": ha, "arm1": [], "arm2": [], "leg1": [], "leg2": []}}
        for side, sgn in ((0, 1.0), (1, -1.0)):
            sh = torso_pt(sgn * tw * 0.92, th * 0.88)
            a1 = pose.shoulder[side]
            d1 = _dir(a1)
            el = (sh[0] + d1[0] * P["arm"][0] * s, sh[1] + d1[1] * P["arm"][0] * s)
            a2 = a1 + pose.elbow[side]
            d2 = _dir(a2)
            hand = (el[0] + d2[0] * P["arm"][1] * s, el[1] + d2[1] * P["arm"][1] * s)
            hip = (rx + sgn * tw * 0.5 * s, ry)
            b1 = pose.hip[side]
            e1 = _dir(b1)
            knee = (hip[0] + e1[0] * P["leg"][0] * s, hip[1] + e1[1] * P["leg"][0] * s)
            b2 = b1 + pose.knee[side]
            e2 = _dir(b2)
            ankle = (knee[0] + e2[0] * P["leg"][1] * s, knee[1] + e2[1] * P["leg"][1] * s)
            foot = (ankle[0] + e2[0] * self.shoe_drop * s, ankle[1] + e2[1] * self.shoe_drop * s)
            for key, val in (("shoulder", sh), ("elbow", el), ("hand", hand), ("hip", hip), ("knee", knee),
                             ("foot", foot)):
                out[key].append(val)
            out["ang"]["arm1"].append(a1)
            out["ang"]["arm2"].append(a2)
            out["ang"]["leg1"].append(b1)
            out["ang"]["leg2"].append(b2)
        return out


# ───────────────────────── move library ─────────────────────────
@dataclass(frozen=True)
class Move:
    name: str
    period: float                       # beats
    fn: Callable[[float, float], Pose]  # (beat position, amplitude) -> Pose  (periodic in `period`)


def _s(tb, per):
    return math.sin(TAU * tb / per)


def _c(tb, per):
    return math.cos(TAU * tb / per)


def _hop(tb):                           # 0 on every beat, 1 mid-beat; parabola-like, never negative
    return abs(math.sin(math.pi * tb))


def _bounce(tb, a):
    h = _hop(tb)
    land = (1.0 - h) ** 4
    return Pose(dy=-0.10 * a * h, squash=0.9 * a * land,
                shoulder=(10 + 22 * a * h, -10 - 22 * a * h), elbow=(8, -8), hip=(0, 0), knee=(0, 0),
                torso=1.5 * a * _s(tb, 2.0))


def _sway(tb, a):
    w = _s(tb, 2.0)
    return Pose(dx=0.12 * a * w, dy=-0.025 * a * (1 - abs(_c(tb, 2.0))), torso=8 * a * w, head=-5 * a * w,
                shoulder=(25 * a * w + 12, 25 * a * w - 12), elbow=(10, -10),
                hip=(8 * a * w, 8 * a * w), knee=(0, 0))


def _clap(tb, a):
    open_ = 0.5 + 0.5 * _c(tb, 1.0)                      # 1 = hands apart (on the beat), 0 = clapped
    ang = 40 + 30 * open_
    return Pose(dy=-0.03 * a * _hop(tb), squash=0.25 * a * (1 - _hop(tb)), torso=2.0 * _s(tb, 2.0),
                shoulder=(ang * a + 10, -(ang * a + 10)), elbow=(-(75 + 8 * open_), 75 + 8 * open_))


def _cheer(tb, a):
    h = _hop(tb / 1.0)
    return Pose(dy=-0.07 * a * h, squash=0.5 * a * (1 - h) ** 4, torso=4 * a * _s(tb, 2.0),
                shoulder=(150 + 18 * a * _s(tb, 1.0), -(150 + 18 * a * _s(tb + 0.5, 1.0))),
                elbow=(10 * _s(tb, 1.0), -10 * _s(tb, 1.0)), hip=(5, -5), knee=(0, 0), head=6 * _s(tb, 2.0))


def _wave(tb, a):
    sw = _s(tb, 2.0)
    return Pose(dx=0.05 * a * sw, dy=-0.02 * a * _hop(tb), torso=4 * a * sw,
                shoulder=(140 + 6 * a, -8), elbow=(35 * _s(tb * 2, 2.0) * a, 6), head=6 * sw)


def _point(tb, a):
    sw = _s(tb, 4.0)
    sgn = 1.0 if (tb / 4.0) % 1.0 < 0.5 else -1.0          # phase test: no float-sign boundary
    ph = _hop(tb)
    return Pose(dx=0.07 * a * sw, dy=-0.04 * a * ph, squash=0.4 * a * (1 - ph) ** 4, torso=7 * a * sw,
                shoulder=(150 if sgn > 0 else 20, -20 if sgn > 0 else -150), elbow=(0, 0),
                hip=(10 * a * sw, 10 * a * sw), knee=(0, 0), head=8 * a * sw)


def _spin(tb, a):
    h = _hop(tb * 2)
    return Pose(turn=360.0 * ((tb / 4.0) % 1.0), dy=-0.10 * a * h, squash=0.5 * a * (1 - h) ** 4,
                shoulder=(70, -70), elbow=(0, 0), hip=(6, -6), knee=(0, 0))


def _jump(tb, a):
    u = (tb / 2.0) % 1.0                                 # one jump per 2 beats
    air = 4 * u * (1 - u)                                # 0 at ground, 1 at the top
    crouch = max(0.0, 1.0 - u * 6) + max(0.0, (u - 0.85) * 6)
    return Pose(dy=-0.42 * a * air, squash=0.9 * a * crouch - 0.3 * a * air,
                shoulder=(30 + 130 * air, -(30 + 130 * air)), elbow=(0, 0),
                hip=(14 * air, -14 * air), knee=(-25 * air, 25 * air))


def _twist(tb, a):
    w = _s(tb, 2.0)
    return Pose(dy=-0.03 * a * _hop(tb), squash=0.3 * a * (1 - _hop(tb)) ** 3, torso=14 * a * w, head=-8 * a * w,
                shoulder=(55 + 30 * a * w, -(55 - 30 * a * w)), elbow=(-70, 70),
                hip=(-8 * a * w, -8 * a * w))


def _robot(tb, a):
    q = math.floor((tb % 4.0) * 1.0)                      # snap once per beat
    up = (0, 1, 0, 1)[int(q) % 4]
    return Pose(dy=-0.015 * a, torso=4 * a * (1 if int(q) % 2 else -1),
                shoulder=(90 if up else 90, -90), elbow=(-90 if up else 0, 90 if not up else 0),
                head=10 * a * (1 if int(q) % 2 else -1), hip=(0, 0), knee=(0, 0))


def _march(tb, a):
    sgn = _s(tb, 2.0)
    lift = max(0.0, abs(sgn)) ** 0.8
    r, l_ = (lift if sgn > 0 else 0.0), (lift if sgn < 0 else 0.0)
    return Pose(dy=-0.05 * a * _hop(tb), torso=2 * sgn * a,
                shoulder=(-35 * a * sgn + 5, 35 * a * sgn - 5), elbow=(40, -40),
                hip=(-(55 * a * r), 55 * a * l_), knee=(70 * a * r, -70 * a * l_))


def _kick(tb, a):
    ph = (tb / 2.0) % 1.0
    k0 = max(0.0, math.sin(math.pi * (ph * 2 % 1.0)))
    right = ph < 0.5
    return Pose(dy=-0.04 * a * k0, torso=-6 * a * k0 * (1 if right else -1),
                shoulder=(40 * (1 if right else -1) + 40, 40 * (-1 if right else 1) - 40), elbow=(10, -10),
                hip=((-70 * a * k0 if right else 0.0), (70 * a * k0 if not right else 0.0)), knee=(0, 0))


def _shimmy(tb, a):
    f = _s(tb * 4, 1.0)
    return Pose(dx=0.05 * a * f, dy=-0.025 * a * abs(f), torso=7 * a * f, head=-5 * a * f,
                shoulder=(55 + 25 * a * f, -(55 + 25 * a * f)), elbow=(-85, 85), hip=(0, 0),
                knee=(10 * a * abs(f), 10 * a * abs(f)))


def _jog(tb, a):
    w = _s(tb * 2, 2.0)                                  # a full step cycle every beat pair → 2 strides/beat
    return Pose(dy=-0.06 * a * abs(_c(tb * 2, 2.0)), torso=6 * a, shoulder=(-50 * a * w + 10, 50 * a * w - 10),
                elbow=(70, -70), hip=(-45 * a * w, 45 * a * w), knee=(40 * a * max(w, 0), 40 * a * max(-w, 0)))


def _disco(tb, a):
    c = _c(tb, 2.0)
    ph = _hop(tb)
    return Pose(dx=0.05 * a * _s(tb, 2.0), dy=-0.05 * a * ph, squash=0.45 * a * (1 - ph) ** 4, torso=7 * a * c,
                shoulder=(90 + 62 * a * c, -90 + 62 * a * c), elbow=(-12, 12), hip=(6 * a * c, 6 * a * c),
                head=-6 * a * c)


def _pump(tb, a):
    h = _hop(tb)
    return Pose(dy=-0.06 * a * h, squash=0.5 * a * (1 - h) ** 4, torso=3 * a * _s(tb, 2.0),
                shoulder=(95 + 75 * a * h, -(95 + 75 * a * h)), elbow=(-35 * (1 - h), 35 * (1 - h)),
                head=-5 * a * h)


def _gallop(tb, a):
    g = _hop(tb)
    right = (tb % 2.0) < 1.0
    return Pose(dx=0.08 * a * _s(tb, 2.0), dy=-0.08 * a * g, squash=0.6 * a * (1 - g) ** 4,
                torso=5 * a * _s(tb, 2.0), shoulder=(60 + 30 * a * g, -(60 + 30 * a * g)), elbow=(-70, 70),
                hip=(-40 * a * g if right else 0.0, 0.0 if right else 40 * a * g),
                knee=(50 * a * g if right else 0.0, 0.0 if right else -50 * a * g))


def _wiggle(tb, a):
    f = _s(tb, 1.0)
    return Pose(dx=0.06 * a * f, dy=-0.02 * a * abs(f), torso=-8 * a * f, head=6 * a * f,
                shoulder=(45 + 30 * a * f, -(45 - 30 * a * f)), elbow=(-60, 60),
                hip=(14 * a * f, 14 * a * f), knee=(8 * a * abs(f), 8 * a * abs(f)))


def _stomp(tb, a):
    lift = _hop(tb)
    right = (tb % 2.0) < 1.0
    lr, ll = (lift, 0.0) if right else (0.0, lift)
    return Pose(dy=-0.04 * a * lift, squash=0.7 * a * (1 - lift) ** 5, torso=(3 if right else -3) * a * lift,
                shoulder=(70 + 40 * a * (lr + 0.3 * ll), -(70 + 40 * a * (ll + 0.3 * lr))), elbow=(-90, 90),
                hip=(-60 * a * lr, 60 * a * ll), knee=(70 * a * lr, -70 * a * ll))


def _follow_through(fn):
    """Secondary motion for every move: forearms trail the upper arms and the head trails the torso (they react to
    what the pose did 0.16 beat ago), and the head nods on every beat. Periodic whenever ``fn`` is."""
    def moved(tb: float, a: float) -> Pose:
        cur, prev = fn(tb, a), fn(tb - 0.16, a)
        k_arm, k_head = 0.55, 0.45
        el = tuple(float(np.clip(cur.elbow[i] + k_arm * (prev.shoulder[i] - cur.shoulder[i]), -150, 150))
                   for i in (0, 1))
        head = (cur.head + k_head * (prev.torso - cur.torso) + 4.0 * a * (_hop(tb) - 0.5)
                + 0.25 * (prev.head - cur.head))
        return replace(cur, elbow=el, head=head)
    return moved


MOVES: dict[str, Move] = {m.name: Move(m.name, m.period, _follow_through(m.fn)) for m in (
    Move("bounce", 2.0, _bounce), Move("sway", 2.0, _sway), Move("clap", 2.0, _clap), Move("cheer", 2.0, _cheer),
    Move("wave", 2.0, _wave), Move("point", 4.0, _point), Move("spin", 4.0, _spin), Move("jump", 2.0, _jump),
    Move("twist", 2.0, _twist), Move("robot", 4.0, _robot), Move("march", 2.0, _march), Move("kick", 2.0, _kick),
    Move("shimmy", 1.0, _shimmy), Move("jog", 1.0, _jog), Move("disco", 2.0, _disco), Move("pump", 2.0, _pump),
    Move("gallop", 2.0, _gallop), Move("wiggle", 1.0, _wiggle), Move("stomp", 2.0, _stomp))}

TIERS: dict[str, tuple[str, ...]] = {
    "low": ("sway", "bounce", "wave", "clap", "wiggle"),
    "mid": ("point", "twist", "march", "cheer", "pump", "stomp"),
    "high": ("jump", "spin", "kick", "robot", "shimmy", "jog", "disco", "gallop"),
}


def pool_for(level: float) -> tuple[str, ...]:
    if level < 0.35:
        return TIERS["low"]
    if level < 0.8:
        return TIERS["low"] + TIERS["mid"]
    return TIERS["mid"] + TIERS["high"]


# victory freeze poses (intro: hold on the line's last word)
FREEZE_POSES = (
    Pose(dy=-0.06, shoulder=(160.0, -160.0), elbow=(10.0, -10.0), hip=(10.0, -10.0), head=6.0),
    Pose(dy=-0.02, shoulder=(150.0, -35.0), elbow=(0.0, 0.0), hip=(18.0, -8.0), torso=-5.0),
    Pose(dy=-0.10, shoulder=(95.0, -95.0), elbow=(-20.0, 20.0), hip=(25.0, -25.0), knee=(-30.0, 30.0)),
    Pose(dy=-0.03, shoulder=(35.0, -150.0), elbow=(0.0, 0.0), hip=(8.0, -18.0), torso=5.0),
)


# ───────────────────────── formations ─────────────────────────
FORMATIONS = ("line", "v", "arc", "two_rows", "cluster", "zigzag", "circle")
PLAN_FORMATIONS = tuple(f for f in FORMATIONS if f != "circle")


def formation(name: str, n: int, t: float = 0.0) -> list[tuple[float, float, float]]:
    """→ [(x fraction of width, depth, scale)] per kid. depth 0 = front row, >0 = further back/higher."""
    idx = np.arange(n)
    c = (n - 1) / 2.0
    if n == 1:
        return [(0.5, 0.0, 1.05)]
    if name == "line":
        return [(float(x), 0.0, 1.0) for x in np.linspace(0.18, 0.82, n)]
    if name == "v":
        return [(0.5 + (i - c) / max(c, 1) * 0.30, abs(i - c) / max(c, 1) * 0.5, 1.08 - 0.22 * abs(i - c) / max(c, 1))
                for i in idx]
    if name == "arc":
        return [(0.5 + (i - c) / max(c, 1) * 0.32, (1 - ((i - c) / max(c, 1)) ** 2) * 0.5,
                 0.88 + 0.14 * (1 - ((i - c) / max(c, 1)) ** 2)) for i in idx]
    if name == "two_rows":
        nf = (n + 1) // 2
        nb = n - nf
        fx = np.linspace(0.20, 0.80, nf) if nf > 1 else np.array([0.5])
        bx = np.linspace(0.36, 0.64, nb) if nb > 1 else np.array([0.5])      # between the front kids
        out = []
        fi = bi = 0
        for i in idx:
            if i % 2 == 0 and fi < nf:
                out.append((float(fx[fi]), 0.0, 1.05))
                fi += 1
            else:
                out.append((float(bx[min(bi, nb - 1)]), 1.0, 0.82))
                bi += 1
        return out
    if name == "cluster":
        return [(0.5 + (i - c) * 0.095, 0.0 if i % 2 == 0 else 0.5, 1.0 if i % 2 == 0 else 0.9) for i in idx]
    if name == "zigzag":
        return [(float(x), 0.0 if i % 2 == 0 else 0.7, 1.05 if i % 2 == 0 else 0.86)
                for i, x in enumerate(np.linspace(0.16, 0.84, n))]
    if name == "circle":
        ang = TAU * idx / n + t
        return [(0.5 + 0.30 * math.cos(a), 0.5 - 0.5 * math.sin(a), 0.95 - 0.13 * math.sin(a)) for a in ang]
    raise KeyError(name)


# ───────────────────────── choreography planner ─────────────────────────
@dataclass(frozen=True)
class Phrase:
    t0: float
    t1: float
    beat0: float
    beat1: float
    moves: tuple[str, ...]
    offsets: tuple[float, ...]          # beats, |o| <= 0.15 (0 during unison)
    formation: str
    unison: bool
    energy: float


def plan_choreography(rng: np.random.Generator, n_kids: int, bm: BeatMap, t0: float, t1: float,
                      energy_fn: Callable[[float], float], formation_every_bars: int = 4,
                      phrase_bars: int | None = None, unison_every_bars: int = 8,
                      formations: tuple[str, ...] = PLAN_FORMATIONS) -> list[Phrase]:
    """Deterministic plan. Phrases start on downbeats; formation changes only at phrase starts."""
    bars = [b for b in bm.bar_starts if t0 - 1e-6 <= b < t1 - 1e-6]
    if not bars:
        return []
    out: list[Phrase] = []
    prev_moves: list[str | None] = [None] * n_kids
    cur_form = None
    last_change_bar = -10**6
    k = 0
    i = 0
    while i < len(bars):
        a = bars[i]
        lvl_here = float(energy_fn(a + 0.5 * bm.bar_seconds_at(a)))
        nb = phrase_bars if phrase_bars else (1 if lvl_here >= 0.95 else 2)
        j = min(i + nb, len(bars))
        b = bars[j] if j < len(bars) else min(t1, a + nb * bm.bar_seconds_at(a))
        lvl = float(np.mean([energy_fn(x) for x in np.linspace(a, b, 5)]))
        pool = pool_for(lvl)
        bar_index = i
        # formation: change every N bars (always on this phrase's downbeat)
        if cur_form is None or bar_index - last_change_bar >= formation_every_bars:
            choices = [f for f in formations if f != cur_form] or list(formations)   # single formation: keep it
            cur_form = choices[int(rng.integers(0, len(choices)))]
            last_change_bar = bar_index
        accent = (bar_index % unison_every_bars == 0) or (lvl >= 1.1 and bar_index % 2 == 0) or rng.random() < 0.12
        moves: list[str] = []
        if accent:
            banned = {m for m in prev_moves if m}
            cand = [m for m in pool if m not in banned] or [m for m in MOVES if m not in banned]
            m = cand[int(rng.integers(0, len(cand)))]
            moves = [m] * n_kids
            offs = [0.0] * n_kids
        else:
            for kid in range(n_kids):
                cand = [m for m in pool if m != prev_moves[kid]] or [m for m in MOVES if m != prev_moves[kid]]
                moves.append(cand[int(rng.integers(0, len(cand)))])
            offs = [float(np.clip(rng.uniform(-0.15, 0.15), -0.15, 0.15)) for _ in range(n_kids)]
        out.append(Phrase(float(a), float(b), float(bm.beat_pos(a)), float(bm.beat_pos(b)), tuple(moves), tuple(offs),
                          cur_form, bool(accent), lvl))
        prev_moves = list(moves)
        i = j
        k += 1
    return out


def _phrase_index(phrases: list[Phrase], t: float) -> int:
    lo = 0
    for k, p in enumerate(phrases):
        if p.t0 <= t:
            lo = k
        else:
            break
    return lo


def pose_at(phrases: list[Phrase], kid: int, bm: BeatMap, t: float, amp: float) -> Pose:
    """Pose of ``kid`` at absolute time t. Blends from the previous phrase's move over 0.25 beat."""
    k = _phrase_index(phrases, t)
    p = phrases[k]
    bp = float(bm.beat_pos(t))
    cur = MOVES[p.moves[kid]].fn(bp + p.offsets[kid], amp)
    if k == 0:
        return cur
    q = phrases[k - 1]
    w = smoothstep((bp - p.beat0) / 0.25)
    if w >= 1.0:
        return cur
    prev = MOVES[q.moves[kid]].fn(bp + q.offsets[kid], amp)
    return lerp_pose(prev, cur, w)


def formation_pos(phrases: list[Phrase], kid: int, n: int, bm: BeatMap, t: float,
                  slide_beats: float = 1.5) -> tuple[float, float, float, float]:
    """(x, depth, scale, slide_speed 0..1): slides from the previous formation after a downbeat change."""
    k = _phrase_index(phrases, t)
    p = phrases[k]
    cur = formation(p.formation, n, 0.0)[kid]
    if k == 0 or phrases[k - 1].formation == p.formation:
        return (*cur, 0.0)
    prev = formation(phrases[k - 1].formation, n, 0.0)[kid]
    u = (float(bm.beat_pos(t)) - p.beat0) / slide_beats
    w = smoothstep(u)
    if u >= 1.0:
        return (*cur, 0.0)
    speed = 4.0 * w * (1 - w)
    return (prev[0] + (cur[0] - prev[0]) * w, prev[1] + (cur[1] - prev[1]) * w,
            prev[2] + (cur[2] - prev[2]) * w, speed)


def with_(p: Pose, **kw) -> Pose:
    return replace(p, **kw)
