"""Object grammars (spec v3 section 3): ``build(genome) -> Built``.

A grammar owns a ``Spec`` (its genome parameters, including *identity* parameters that keep the object recognisable)
and per-word ``restrict`` rules (colour families, allowed parts). The shared helpers here keep grammars short.
Objects are normalised: height 1.0, standing on y = 0, centred on x/z, facing +z (eyes look at the camera).
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

from engine.core.consts import IDENTITY_ASPECT, IDENTITY_MIN_PARTS, RECOGNISE_TRIES
from engine.core.params import build_context
from engine.core.seedtree import Node, SeedTree
from engine.core.variation import ParamLog
from engine.geom.material import Material
from engine.geom.mesh import Mesh, merge, transform
from engine.geom.xform import compose, rot, scale, translate
from engine.unique.genome import Genome, Spec

GRAMMARS: dict[str, Grammar] = {}


@dataclass
class Part:
    mesh: Mesh
    material: Material = field(default_factory=Material)
    name: str = ""


@dataclass
class Built:
    parts: list[Part]
    eye_pos: np.ndarray                      # where the eye pair is centred (object space)
    eye_radius: float
    eye_gap: float
    eye_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    pupil: tuple[float, float] = (0.0, 0.0)
    meta: dict = field(default_factory=dict)
    eye_style: object = None

    def merged(self) -> Mesh:
        return merge([p.mesh for p in self.parts])


class Grammar:
    """Base class. Subclasses define ``spec`` (meso genome as P descriptors), ``restrict(word)`` (identity / colour anchoring,
    values may be P descriptors or lists), ``required_parts`` and ``_build``. ``build`` runs ``_build`` inside a micro-variation
    context: every ``P(...)`` inside draws from ``node``'s per-name streams and is logged, so two builds of the same genome with
    different micro seeds differ in every part."""
    name = "grammar"
    spec: Spec
    required_parts: tuple[str, ...] = ()

    def restrict(self, word: str) -> dict:
        return {}

    def _build(self, g: Genome, word: str) -> Built:  # pragma: no cover - interface
        raise NotImplementedError

    def build(self, g: Genome, word: str, node: Node | None = None, log: ParamLog | None = None) -> Built:
        from engine.creative.eyes import draw_eye_style
        node = node or SeedTree(0).node(f"build/{self.name}/{word}")
        from engine.geom.recognise import check
        with build_context(node, log):
            problems: list[str] = []
            for attempt in range(RECOGNISE_TRIES):          # a build that fails its identity rules is redrawn (fresh micro variation)
                built = self._build(g, word)
                problems = check(built, word)
                if not problems:
                    break
            built.meta["grammar"] = self.name
            built.meta["recognition"] = problems
            built.meta["recognition_tries"] = attempt + 1
            built.eye_style = draw_eye_style("eyes")
            es = built.eye_style
            built.eye_radius *= es.size_mul
            built.eye_gap *= es.gap_mul
        return built

    def verify(self, built: Built) -> list[str]:
        """Identity / sanity failures of a build (empty = fine): closed parts, required parts present, plausible footprint."""
        bad = []
        names = {p.name for p in built.parts}
        bad += [f"missing part {n}" for n in self.required_parts if n not in names]
        if len(built.parts) < IDENTITY_MIN_PARTS:
            bad.append("too few parts")
        for p in built.parts:
            if p.mesh.n_triangles and not p.mesh.is_closed_manifold():
                bad.append(f"open mesh {p.name}")
        m = built.merged()
        ext = m.size()
        if not np.isfinite(m.pos).all():
            bad.append("non-finite vertices")
        elif not IDENTITY_ASPECT[0] <= max(ext[0], ext[2]) / max(ext[1], 1e-9) <= IDENTITY_ASPECT[1]:
            bad.append("implausible aspect")
        return bad


def register(grammar: Grammar) -> Grammar:
    GRAMMARS[grammar.name] = grammar
    return grammar


# ───────────────────────── colour helpers ─────────────────────────
def hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(float(h) % 1.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1)))


def lerp3(a, b, t: float) -> tuple[float, float, float]:
    return tuple(float(x * (1 - t) + y * t) for x, y in zip(a, b, strict=True))


def vcolor(mesh: Mesh, fn) -> Mesh:
    """Per-vertex colour from ``fn(pos (N,3), nrm (N,3)) -> (N,3) rgb``."""
    mesh.with_normals()
    rgb = np.clip(np.asarray(fn(mesh.pos.astype(np.float64), mesh.nrm.astype(np.float64)), np.float32), 0, 1)
    mesh.col = np.concatenate([rgb, np.ones((len(rgb), 1), np.float32)], 1)
    return mesh


def hash3(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Cheap deterministic per-point hash in [0, 1)."""
    q = np.floor(p).astype(np.int64)
    n = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791) ^ (seed * 2654435761)
    n = (n ^ (n >> 13)) * 1274126177
    return ((n ^ (n >> 16)) & 0xFFFF) / 65536.0


def place(mesh: Mesh, pos=(0, 0, 0), rot_deg=(0, 0, 0), scl=(1, 1, 1)) -> Mesh:
    """scale -> rotate (x, y, z) -> translate."""
    return transform(mesh, compose(translate(*pos), rot("y", rot_deg[1]), rot("x", rot_deg[0]), rot("z", rot_deg[2]),
                                   scale(*scl)))


def normalise(parts: list[Part], eye_pos: np.ndarray, eye_r: float, eye_gap: float, height: float = 1.0
              ) -> tuple[list[Part], np.ndarray, float, float, float]:
    """Scale to ``height`` (bbox y), put the bottom on y = 0 and centre x/z. Returns the new parts, eye pos/radius/gap
    and the scale factor used."""
    allm = merge([p.mesh for p in parts])
    lo, hi = allm.bbox()
    ext = hi - lo
    # fit by overall footprint, not height alone: a long bus or a wide elephant must still fit the object slot
    s = height / max(float(ext[1]), 0.6 * float(ext[2]), 0.9 * float(ext[0]), 1e-6)
    shift = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2], np.float64)
    m = compose(scale(s), translate(*shift))
    out = [Part(transform(p.mesh, m), p.material, p.name) for p in parts]
    ep = (np.append(eye_pos, 1.0) @ m.T)[:3]
    return out, ep, eye_r * s, eye_gap * s, s


def spread(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def unit_color(h: float, s: float, v: float, arcs=None, sat=(0.0, 1.0), val=(0.0, 1.0)) -> tuple[float, float, float]:
    """Map unit colour genes (0..1) into the word's allowed family: hue into one of the (start, end) arcs, saturation
    and value into their ranges."""
    if arcs:
        widths = np.array([max(b - a, 1e-6) for a, b in arcs])
        pos = (h % 1.0) * widths.sum()
        for (a, b), w in zip(arcs, widths, strict=True):
            if pos <= w:
                h = a + pos
                break
            pos -= w
    return hsv(h, spread(*sat, s), spread(*val, v))
