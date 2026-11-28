"""Cast generator (derived spec §15.1): skin(8) × hair style(6) × hair colour(8) × clothes × accessory,
drawn from the seeded RNG. Honours --cast boys|girls|mixed. Pure, deterministic, no I/O."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SKIN = ["#fbd9c0", "#f2c29b", "#e0a878", "#c98a5b", "#a8693c", "#8a4f2b", "#6b3a1f", "#4d2a16"]
HAIR_COL = ["#1c1209", "#3a2312", "#6b4423", "#a9702e", "#d9a441", "#e8d08a", "#b4381c", "#7a3f8f"]
TOPS = ["#e01b1b", "#ff6a00", "#f2b705", "#22b24c", "#0aa8c8", "#3030e8", "#8a25e0", "#e01b9a", "#ff4f7a",
        "#14b8a6"]
BOTTOMS = ["#2a56c8", "#1c2f6b", "#3a3a4a", "#7a4a2a", "#2e8b57", "#8e44ad", "#c0392b", "#f4f1e8"]
SHOES = ["#f4f4f4", "#ffd400", "#e01b1b", "#2a56c8", "#222222", "#22b24c"]
ACC = ["#ffd400", "#e01b1b", "#2a56c8", "#22b24c", "#ff4f7a", "#8a25e0"]
PROPORTIONS = ["chibi", "kid", "tall"]
BOY_HAIR = ["short", "spiky", "afro"]
GIRL_HAIR = ["bob", "ponytail", "pigtails", "afro", "short"]
ACCESSORIES = [None, None, "glasses", "cap", "backpack"]       # None twice: not every kid has one
GIRL_ACCESSORIES = [None, "bow", "bow", "glasses", "backpack"]


@dataclass(frozen=True)
class KidSpec:
    index: int
    proportion: str
    gender: str                 # "boy" | "girl" (drives hair/accessory pools only)
    hair_style: str
    skin: str
    hair: str
    top: str
    bottom: str
    shoes: str
    accessory: str | None
    acc_color: str

    @property
    def key(self) -> str:
        return f"{self.proportion}/{self.hair_style}/{self.skin}/{self.hair}/{self.top}"


def generate_cast(rng: np.random.Generator, n: int | None = None, cast: str = "mixed") -> list[KidSpec]:
    """3–6 kids (n drawn if None). Distinct shirt colours; at least two proportions; skin tones vary."""
    if cast not in ("boys", "girls", "mixed"):
        cast = "mixed"
    if n is None:
        n = int(rng.integers(3, 7))
    n = max(1, min(n, 6))
    tops = [TOPS[i] for i in rng.permutation(len(TOPS))[:n]]
    skins = [SKIN[i] for i in rng.permutation(len(SKIN))[:n]]
    if cast == "boys":
        genders = ["boy"] * n
    elif cast == "girls":
        genders = ["girl"] * n
    else:
        genders = ["boy" if i % 2 == 0 else "girl" for i in range(n)]
        genders = [genders[i] for i in rng.permutation(n)]
        if n >= 2 and len(set(genders)) == 1:
            genders[0] = "girl" if genders[0] == "boy" else "boy"
    props = [PROPORTIONS[int(rng.integers(0, 3))] for _ in range(n)]
    if n >= 2 and len(set(props)) == 1:
        props[0] = PROPORTIONS[(PROPORTIONS.index(props[0]) + 1) % 3]
    out: list[KidSpec] = []
    used: set[tuple[str, str]] = set()
    for i in range(n):
        g = genders[i]
        styles = BOY_HAIR if g == "boy" else GIRL_HAIR
        for _ in range(12):
            st = styles[int(rng.integers(0, len(styles)))]
            hc = HAIR_COL[int(rng.integers(0, len(HAIR_COL)))]
            if (st, hc) not in used:
                break
        used.add((st, hc))
        acc = (ACCESSORIES if g == "boy" else GIRL_ACCESSORIES)[int(rng.integers(0, 5))]
        out.append(KidSpec(i, props[i], g, st, skins[i], hc, tops[i], BOTTOMS[int(rng.integers(0, len(BOTTOMS)))],
                           SHOES[int(rng.integers(0, len(SHOES)))], acc, ACC[int(rng.integers(0, len(ACC)))]))
    return out
