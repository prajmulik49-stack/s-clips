"""Googly-eye geometry (the channel's signature): a white flattened eyeball, a black pupil that can be offset (pupil
physics drives the offset per frame later) and a tiny highlight. Eyes face +z and are built at the origin."""
from __future__ import annotations

from engine.geom import primitives as P
from engine.geom.mesh import Mesh, transform
from engine.geom.xform import compose, scale, translate


def googly_eye(radius: float, pupil: tuple[float, float] = (0.0, 0.0), pupil_frac: float = 0.50,
               lid: float = 0.0) -> tuple[Mesh, Mesh, Mesh]:
    """Returns (white, pupil, highlight). ``pupil`` in -1..1 inside the eye; ``lid`` 0 open .. 1 closed (squashes the
    eye vertically for a blink)."""
    sq = max(1.0 - 0.92 * lid, 0.08)
    white = transform(P.sphere(1.0, 14, 22), compose(scale(radius, radius * sq, radius * 0.55)))
    pr = radius * pupil_frac
    room = radius - pr
    px, py = pupil[0] * room, pupil[1] * room * sq
    pup = transform(P.sphere(1.0, 12, 18), compose(translate(px, py, radius * 0.40), scale(pr, pr * sq, pr * 0.55)))
    hl = transform(P.sphere(1.0, 8, 12),
                   compose(translate(px + pr * 0.32, py + pr * 0.34 * sq, radius * 0.40 + pr * 0.45),
                           scale(pr * 0.24, pr * 0.24 * sq, pr * 0.14)))
    white.colored((0.99, 0.99, 1.0))
    pup.colored((0.03, 0.03, 0.05))
    hl.colored((1.0, 1.0, 1.0))
    return white, pup, hl


def eye_pair(radius: float, gap: float, pupil_l=(0.0, 0.0), pupil_r=(0.0, 0.0), lid: float = 0.0) -> list[tuple[str, Mesh]]:
    """Two eyes centred on x = 0 (``gap`` = distance between centres). Returns [(kind, mesh)] with kind in
    white/pupil/highlight so each can take its own material."""
    out: list[tuple[str, Mesh]] = []
    for sgn, pup in ((-1.0, pupil_l), (1.0, pupil_r)):
        for kind, m in zip(("white", "pupil", "highlight"), googly_eye(radius, pup, lid=lid), strict=True):
            out.append((kind, transform(m, translate(sgn * gap / 2, 0.0, 0.0))))
    return out
