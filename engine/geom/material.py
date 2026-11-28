"""Surface description shared by grammars (geometry side) and the toy shader (render side)."""
from __future__ import annotations

from dataclasses import dataclass

PATTERNS = {"solid": 0, "gradient": 1, "stripes": 2, "dots": 3, "speckle": 4, "rainbow": 5, "checker": 6}


@dataclass
class Material:
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    col2: tuple[float, float, float] = (1.0, 1.0, 1.0)
    pattern: str = "solid"
    pscale: float = 3.0
    pphase: float = 0.0
    spec: float = 0.55
    shin: float = 48.0
    rim_col: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rim: float = 0.22
    emit: float = 0.0
