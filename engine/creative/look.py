"""Shader look genome (spec v3 section 4): rim strength, specular size/gain, wrap amount, fill, exposure, vignette and grain are
sampled per video and per scene - the same geometry never gets the same lighting character twice."""
from __future__ import annotations

from dataclasses import dataclass

from engine.core.params import P


@dataclass
class Look:
    wrap: float
    rim_pow: float
    fill: float
    expo: float
    spec_gain: float
    vig: float
    grain: float


def draw_look(key: str) -> Look:
    return Look(wrap=P((0.25, 0.7), f"{key}.wrap"), rim_pow=P((2.0, 4.5), f"{key}.rimpow"), fill=P((0.3, 0.65), f"{key}.fill"),
                expo=P((0.94, 1.1), f"{key}.expo"), spec_gain=P((0.7, 1.3), f"{key}.spec"), vig=P((0.08, 0.3), f"{key}.vig"),
                grain=P((0.0, 0.012), f"{key}.grain"))
