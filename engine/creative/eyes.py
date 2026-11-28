"""Eye style genome (spec v3 sections 0 and 3): eyeball flattening, pupil size, highlight shape/offset, lid droop, gaze
bias, eyeball tint, spacing and size multipliers, spring stiffness/damping and blink behaviour - all sampled per object
(the same googly-eye rig, never the same eyes)."""
from __future__ import annotations

from dataclasses import dataclass

from engine.core.params import P


@dataclass
class EyeStyle:
    depth: float            # eyeball z flatten (fraction of radius)
    pupil_frac: float
    pupil_push: float       # how far the pupil sits proud of the eyeball
    pupil_squash: float
    hl_size: float
    hl_dx: float
    hl_dy: float
    hl_push: float
    white_tint: tuple[float, float, float]
    pupil_tint: tuple[float, float, float]
    size_mul: float
    gap_mul: float
    stiffness: float
    damping: float
    gain: float
    blink_min: float        # seconds between blinks
    blink_max: float
    blink_len: int          # frames
    idle_amp_x: float
    idle_amp_y: float
    lid_droop: float


def draw_eye_style(key: str) -> EyeStyle:
    tint = P((0.0, 0.05), f"{key}.wt")
    return EyeStyle(
        depth=P((0.45, 0.65), f"{key}.depth"), pupil_frac=P((0.38, 0.62), f"{key}.pupil"), pupil_push=P((0.3, 0.5), f"{key}.push"),
        pupil_squash=P((0.45, 0.7), f"{key}.psq"), hl_size=P((0.18, 0.32), f"{key}.hl"), hl_dx=P((0.22, 0.42), f"{key}.hldx"),
        hl_dy=P((0.24, 0.44), f"{key}.hldy"), hl_push=P((0.35, 0.6), f"{key}.hlpush"),
        white_tint=(1.0 - tint, 1.0 - P((0.0, 0.04), f"{key}.wt2"), 1.0 - P((0.0, 0.06), f"{key}.wt3")),
        pupil_tint=(P((0.0, 0.08), f"{key}.pt1"), P((0.0, 0.08), f"{key}.pt2"), P((0.0, 0.12), f"{key}.pt3")),
        size_mul=P((0.9, 1.2), f"{key}.size"), gap_mul=P((0.85, 1.2), f"{key}.gap"),
        stiffness=P((45.0, 95.0), f"{key}.k"), damping=P((4.5, 9.5), f"{key}.c"), gain=P((0.014, 0.03), f"{key}.gain"),
        blink_min=P((1.6, 3.0), f"{key}.bmin"), blink_max=P((3.4, 6.2), f"{key}.bmax"), blink_len=P((4, 8), f"{key}.blen", integer=True),
        idle_amp_x=P((0.08, 0.26), f"{key}.ix"), idle_amp_y=P((0.05, 0.18), f"{key}.iy"), lid_droop=P((0.0, 0.28), f"{key}.droop"))
