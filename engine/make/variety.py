"""Everything that makes two videos look different (YouTube dislikes repetitive / reused content).

Layers, all drawn from the run's seeded RNG, none from a fixed list that can run out:
* colours   - generated on the colour wheel for every block (letters, captions) and every run palette; never a
              fixed palette, so the same word is practically never the same colour twice;
* fonts     - any font that has sprites for the letter;
* plates    - any background plate, colour-rotated by a random hue per block;
* 3D models - every built variant of the word (``<word_id>`` and ``<word_id>__v2``, ``__v3`` ...), colour-rotated
              within a range that still looks like the thing (an apple can be green, a frog not purple);
* footage   - fetched fresh at run time (engine/stock/runtime.py).

``Ledger`` remembers what the last few videos used per letter (registry.sqlite stores only these small choices) and
the planner steers away from it; inside one video the second pass of a letter never repeats the first pass.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

from engine.assets.objects import is_built
from engine.color import delta_e_hex
from engine.compose import imaging as I  # noqa: N812
from engine.config import ROOT

LEDGER_RUNS = 3

# word -> (lo, hi) degrees of colour rotation that still reads as the object; default = a small nudge
OBJ_HUE: dict[str, tuple[float, float]] = {
    "apple": (-25, 115), "lemon": (-35, 70), "car": (-180, 180), "rocket": (-180, 180), "motorcycle": (-180, 180),
    "guitar": (-180, 180), "butterfly": (-180, 180), "parrot": (-180, 180), "unicorn": (-180, 180),
    "octopus": (-180, 180), "jelly": (-180, 180), "quilt": (-180, 180), "zipper": (-180, 180),
    "dinosaur": (-70, 70), "frog": (-60, 100), "snake": (-80, 80), "turtle": (-40, 40), "igloo": (-15, 15),
    "waterfall": (-30, 30), "volcano": (-30, 30), "nose": (0, 0), "x-ray": (0, 0), "yak": (0, 0),
}
ACTIONS = ("hop", "sway", "wiggle", "walk_bob", "spin")


def hsv_hex(h: float, s: float, v: float) -> str:
    r, g, b = colorsys.hsv_to_rgb((h % 360.0) / 360.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1)))
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def hue_of(hex_: str) -> float:
    r, g, b = (int(hex_[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    return colorsys.rgb_to_hsv(r, g, b)[0] * 360.0


def hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def run_palette(rng: np.random.Generator, n: int = 6) -> list[str]:
    """Vivid run-wide palette (intro letters, title, confetti, chorus): golden-angle steps from a random hue."""
    h0 = float(rng.uniform(0, 360))
    step = float(rng.choice([137.5, 150.0, 120.0, 100.0]))
    return [hsv_hex(h0 + i * step, float(rng.uniform(0.74, 0.96)), float(rng.uniform(0.84, 1.0))) for i in range(n)]


def block_colors(rng: np.random.Generator, bg_hex: str, prev_hue: float | None = None,
                 avoid_hues: tuple[float, ...] = ()) -> tuple[str, str, tuple[str, str]]:
    """(upper, lower, (caption1, caption2)) generated fresh. Letters need contrast against the plate, a different hue
    from the previous block, and (when possible) from what this letter was last time."""
    upper = None
    for _ in range(60):
        h = float(rng.uniform(0, 360))
        c = hsv_hex(h, float(rng.uniform(0.72, 0.98)), float(rng.uniform(0.80, 1.0)))
        if delta_e_hex(c, bg_hex) < 36:
            continue
        if prev_hue is not None and hue_gap(h, prev_hue) < 45:
            continue
        if any(hue_gap(h, a) < 30 for a in avoid_hues):
            continue
        upper = c
        break
    if upper is None:                                           # constraints too tight: take the best-contrast try
        upper = hsv_hex(float(rng.uniform(0, 360)), 0.9, 0.9)
    lower = upper if rng.random() < 0.65 else hsv_hex(hue_of(upper) + float(rng.uniform(40, 170)), 0.85, 0.95)
    ch = float(rng.uniform(0, 360))
    cap1 = hsv_hex(ch, 0.88, float(rng.uniform(0.60, 0.80)))
    cap2 = hsv_hex(ch + float(rng.uniform(110, 200)), 0.88, float(rng.uniform(0.55, 0.78)))
    for _ in range(20):
        if delta_e_hex(cap1, bg_hex) >= 40 and delta_e_hex(cap2, bg_hex) >= 40:
            break
        ch = float(rng.uniform(0, 360))
        cap1, cap2 = hsv_hex(ch, 0.9, 0.62), hsv_hex(ch + 150, 0.9, 0.58)
    return upper, lower, (cap1, cap2)


def object_variants(word_id: str) -> list[str]:
    """Every fully built model of the word: the base object plus ``<word_id>__v2``, ``__v3`` ..."""
    root = ROOT / "assets/objects"
    out = [word_id] if is_built(word_id) else []
    out += sorted(p.name for p in root.glob(f"{word_id}__v*")      # a variant needs its credit file (CC-BY)
                  if p.is_dir() and is_built(p.name) and (p / "source.json").exists())
    return out


def object_hue(rng: np.random.Generator, word: str) -> float:
    lo, hi = OBJ_HUE.get(word, (-20.0, 20.0))
    if hi <= lo or rng.random() < 0.25:                         # a quarter of the time: the natural colours
        return 0.0
    return float(rng.uniform(lo, hi))


def plate_hue(rng: np.random.Generator) -> float:
    return float(rng.uniform(-110, 110))


def pick_avoiding(rng: np.random.Generator, options: list, *avoid_sets: set):
    """One rng draw. Drops the avoid-sets (last one first) until something is left, so a tiny pool can still repeat
    - but only when nothing else is available."""
    sets = [set(s) for s in avoid_sets]
    while True:
        pool = [o for o in options if not any(o in s for s in sets)]
        if pool or not sets:
            break
        sets.pop()
    pool = pool or list(options)
    return pool[int(rng.integers(0, len(pool)))]


@dataclass
class Ledger:
    """What the last LEDGER_RUNS videos used, per letter (from registry rows' ``blocks``)."""
    rows: list[dict] = field(default_factory=list)

    def recent(self, letter: str, key: str) -> set:
        out = set()
        for run in self.rows[:LEDGER_RUNS]:
            for b in run.get("blocks", []):
                if b.get("letter") == letter and b.get(key) is not None:
                    out.add(b[key])
        return out

    def recent_hues(self, letter: str) -> tuple[float, ...]:
        return tuple(hue_of(c) for c in self.recent(letter, "upper"))


def shift_hex(hex_: str, deg: float, sat: float = 1.35) -> str:
    """The colour a plate pixel of ``hex_`` becomes after the plate's hue rotation (for contrast checks)."""
    px = np.array([[[int(hex_[i:i + 2], 16) for i in (1, 3, 5)]]], np.uint8)
    r, g, b = (int(x) for x in I.rotate_hue(px, deg, sat)[0, 0])
    return f"#{r:02x}{g:02x}{b:02x}"
