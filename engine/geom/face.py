"""Googly-eye geometry (the channel's signature): a flattened eyeball, a pupil that can be offset and a highlight.
Eyes face +z and are built at the origin. All proportions come from an ``EyeStyle`` (engine/creative/eyes.py)."""
from __future__ import annotations

from engine.geom import primitives as P
from engine.geom.mesh import Mesh, transform
from engine.geom.xform import compose, scale, translate

HL_THICK = 0.6                       # highlight thickness relative to its width (structural)


def googly_eye(radius: float, style, pupil: tuple[float, float] = (0.0, 0.0), lid: float = 0.0) -> tuple[Mesh, Mesh, Mesh]:
    """(white, pupil, highlight). ``pupil`` in -1..1 inside the eye; ``lid`` 0 open .. 1 closed (squashes vertically)."""
    sq = max(1.0 - 0.92 * lid, 0.08)
    white = transform(P.sphere(1.0, 14, 22), compose(scale(radius, radius * sq, radius * style.depth)))
    pr = radius * style.pupil_frac
    room = radius - pr
    px, py = pupil[0] * room, pupil[1] * room * sq
    pz = radius * style.pupil_push
    pup = transform(P.sphere(1.0, 12, 18), compose(translate(px, py, pz), scale(pr, pr * sq, pr * style.pupil_squash)))
    hl = transform(P.sphere(1.0, 8, 12), compose(translate(px + pr * style.hl_dx, py + pr * style.hl_dy * sq, pz + pr * style.hl_push),
                                                 scale(pr * style.hl_size, pr * style.hl_size * sq, pr * style.hl_size * HL_THICK)))
    white.colored(style.white_tint)
    pup.colored(style.pupil_tint)
    hl.colored((1.0, 1.0, 1.0))
    return white, pup, hl


def eye_pair(radius: float, gap: float, style, pupil_l=(0.0, 0.0), pupil_r=(0.0, 0.0), lid: float = 0.0) -> list[tuple[str, Mesh]]:
    out: list[tuple[str, Mesh]] = []
    for sgn, pup in ((-1.0, pupil_l), (1.0, pupil_r)):
        for kind, m in zip(("white", "pupil", "highlight"), googly_eye(radius, style, pup, lid), strict=True):
            out.append((kind, transform(m, translate(sgn * gap / 2, 0.0, 0.0))))
    return out
