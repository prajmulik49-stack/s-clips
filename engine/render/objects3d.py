"""Built grammar objects -> GPU parts (+ googly eyes), ready for ``stage_scene``."""
from __future__ import annotations

import numpy as np

from engine.geom import face
from engine.geom.grammar import Built
from engine.geom.material import Material
from engine.geom.xform import translate
from engine.render.letters3d import Part
from engine.render.toy import ToyRenderer

EYE_MATS = {"white": Material(spec=0.9, shin=90, rim=0.0), "pupil": Material(spec=0.8, shin=120, rim=0.0),
            "highlight": Material(spec=0.0, rim=0.0, emit=0.9)}


def object_parts(tr: ToyRenderer, built: Built, eyes: bool = True, pupil=None, lid: float = 0.0) -> list[Part]:
    parts = [Part(tr.upload(p.mesh.copy()), p.material) for p in built.parts if p.mesh.n_triangles]
    if eyes:
        pl = pupil if pupil is not None else built.pupil
        for kind, em in face.eye_pair(built.eye_radius, built.eye_gap, built.eye_style, pl, pl, lid):
            parts.append(Part(tr.upload(em), EYE_MATS[kind], translate(*built.eye_pos)))
    return parts


def fingerprint_image(gl, tr: ToyRenderer, parts: list[Part], yaw: float = 22.0, size: int = 96) -> np.ndarray:
    """The object alone on a flat grey stage, tightly framed, as a small RGB square - what the perceptual hash sees
    (the background/floor of the show must not influence it)."""
    import cv2

    from engine.render.letters3d import Placed, Stage, stage_scene
    grey = (0.55, 0.55, 0.55)
    st = Stage(top=grey, mid=grey, bot=grey, glow_col=(0.0, 0.0, 0.0), floor=grey, floor2=grey, reflectivity=0.0,
               eye=(0.0, 0.55, 2.25), target=(0.0, 0.5, 0.0), fov=34.0)
    gl.begin((*grey, 1.0))
    stage_scene(tr, st, [Placed(parts, (0, 0, 0), yaw=yaw, shadow=0.0)])
    gl.end()
    im = gl.read(3)
    h, w = im.shape[:2]
    c = min(h, w)
    crop = im[(h - c) // 2:(h + c) // 2, (w - c) // 2:(w + c) // 2]
    bg = np.array([round(0.55 * 255)] * 3, np.int16)
    dev = np.abs(crop.astype(np.int16) - bg).max(axis=2) > 10          # pixels that belong to the object
    ys, xs = np.nonzero(dev)
    if len(xs) > 50:                                                  # tight square crop around the silhouette
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        half = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.56) + 2
        pad = np.pad(crop, ((half, half), (half, half), (0, 0)), constant_values=int(bg[0]))
        crop = pad[cy:cy + 2 * half, cx:cx + 2 * half]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def fingerprint_object(gl, tr: ToyRenderer, grammar, genome: dict, word: str) -> int:
    """Perceptual hash of a genome's canonical look (default micro seed): build, render alone on flat grey, dHash."""
    from engine.render.letters3d import release_parts
    from engine.unique.fingerprint import dhash64
    parts = object_parts(tr, grammar.build(genome, word))
    h = dhash64(fingerprint_image(gl, tr, parts))
    release_parts(parts)
    return h


__all__ = ["EYE_MATS", "fingerprint_image", "fingerprint_object", "np", "object_parts"]
