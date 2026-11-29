"""3D letters from font outlines: fontTools -> flattened contours -> shapely (clean, overlap-free, holes) -> earcut
caps + beveled walls. Pure numpy/shapely; the result is a closed manifold ``Mesh`` plus eye anchors.
"""
from __future__ import annotations

import functools
import math
from functools import lru_cache
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from engine.config import ROOT
from engine.geom.mesh import Mesh, smooth_normals


def font_paths() -> list[Path]:
    """Every font available to the engine: ``fonts/`` (drop yours here) and the bundled ``assets/fonts/``. Scanned once per process
    (``font_paths.cache_clear()`` after adding fonts)."""
    return list(_scan_fonts())


@lru_cache(maxsize=1)
def _scan_fonts() -> tuple[Path, ...]:
    found: dict[str, Path] = {}
    for d in (ROOT / "assets/fonts", ROOT / "fonts"):
        if d.exists():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in (".ttf", ".otf"):
                    found[p.stem.lower()] = p
    return tuple(found[k] for k in sorted(found))


font_paths.cache_clear = _scan_fonts.cache_clear  # type: ignore[attr-defined]


class _FlatPen(BasePen):
    """Flatten quadratic/cubic curves into polylines (font units)."""

    def __init__(self, glyph_set, step: float):
        super().__init__(glyph_set)
        self.step = step
        self.contours: list[list[tuple[float, float]]] = []
        self._cur: list[tuple[float, float]] = []

    def _moveTo(self, pt):  # noqa: N802
        self._cur = [pt]

    def _lineTo(self, pt):  # noqa: N802
        self._cur.append(pt)

    def _curveToOne(self, p1, p2, p3):  # noqa: N802
        p0 = self._cur[-1]
        n = max(4, int(math.ceil((math.dist(p0, p1) + math.dist(p1, p2) + math.dist(p2, p3)) / self.step)))
        for i in range(1, n + 1):
            t = i / n
            a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
            self._cur.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
                              a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))

    def _qCurveToOne(self, p1, p2):  # noqa: N802
        p0 = self._cur[-1]
        n = max(3, int(math.ceil((math.dist(p0, p1) + math.dist(p1, p2)) / self.step)))
        for i in range(1, n + 1):
            t = i / n
            a, b, c = (1 - t) ** 2, 2 * (1 - t) * t, t * t
            self._cur.append((a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1]))

    def _closePath(self):  # noqa: N802
        if len(self._cur) > 2:
            self.contours.append(self._cur)
        self._cur = []

    _endPath = _closePath  # noqa: N815


@functools.lru_cache(maxsize=64)
def _font(path: str) -> TTFont:
    return TTFont(path, lazy=True)


def has_glyph(font_path: Path | str, ch: str) -> bool:
    f = _font(str(font_path))
    return ord(ch) in f.getBestCmap()


def cap_height(font_path: Path | str) -> float:
    f = _font(str(font_path))
    os2 = f.get("OS/2")
    ch = getattr(os2, "sCapHeight", 0) if os2 else 0
    return float(ch or 0.7 * f["head"].unitsPerEm)


@functools.lru_cache(maxsize=4096)
def glyph_geometry(font_path: str, ch: str) -> Polygon | MultiPolygon | None:
    """Overlap-free outline of one glyph in font units (outers minus holes, via the winding of the contours)."""
    f = _font(font_path)
    name = f.getBestCmap().get(ord(ch))
    if name is None:
        return None
    upm = f["head"].unitsPerEm
    gs = f.getGlyphSet()
    pen = _FlatPen(gs, step=0.012 * upm)
    gs[name].draw(pen)
    if not pen.contours:
        return None

    def signed_area(c):
        a = np.asarray(c)
        return 0.5 * float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]))

    areas = [signed_area(c) for c in pen.contours]
    outer_sign = math.copysign(1.0, max(areas, key=abs))
    outers = [Polygon(c).buffer(0) for c, a in zip(pen.contours, areas, strict=True) if math.copysign(1.0, a) == outer_sign]
    holes = [Polygon(c).buffer(0) for c, a in zip(pen.contours, areas, strict=True) if math.copysign(1.0, a) != outer_sign]
    geom = unary_union(outers)
    if holes:
        geom = geom.difference(unary_union(holes))
    geom = geom.simplify(0.0008 * upm, preserve_topology=True)
    if geom.is_empty:
        return None
    return geom


def _inset_dirs(ring: np.ndarray) -> np.ndarray:
    """Per-vertex unit inset direction (material is on the left of a CCW outer / CW hole ring), mitered and clamped."""
    prev_e = ring - np.roll(ring, 1, axis=0)
    next_e = np.roll(ring, -1, axis=0) - ring
    prev_e /= np.maximum(np.linalg.norm(prev_e, axis=1, keepdims=True), 1e-12)
    next_e /= np.maximum(np.linalg.norm(next_e, axis=1, keepdims=True), 1e-12)
    n1 = np.stack([-prev_e[:, 1], prev_e[:, 0]], 1)
    n2 = np.stack([-next_e[:, 1], next_e[:, 0]], 1)
    bis = n1 + n2
    ln = np.linalg.norm(bis, axis=1, keepdims=True)
    bis = np.where(ln > 1e-9, bis / np.maximum(ln, 1e-12), n1)
    miter = 1.0 / np.maximum(np.sum(bis * n1, axis=1, keepdims=True), 0.4)
    return bis * miter


def extrude_polygon(poly: Polygon, depth: float, bevel: float, steps: int = 4) -> Mesh:
    """Extrude one polygon (with holes) along z in [-depth/2, +depth/2] with a quarter-round bevel of size ``bevel``
    (in the polygon's units) on both faces. Closed, outward-wound, smooth-shaded."""
    bevel = float(min(bevel, depth / 2 - 1e-4))
    poly = orient(poly, 1.0)                                  # exterior CCW, holes CW -> material on the left
    rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in poly.interiors]
    # earcut silently drops exactly-collinear vertices, which would leave T-junctions on the cap boundary: a
    # deterministic ~2e-6 jitter (0.0002 % of a letter) keeps every ring vertex in the triangulation
    jit = np.random.Generator(np.random.PCG64(len(rings[0]) * 7919 + int(abs(rings[0].sum()) * 1e4) % 100003))
    rings = [r + jit.normal(0.0, 2e-6, r.shape) for r in rings]
    dirs = [_inset_dirs(r) for r in rings]
    for _ in range(14):                                       # thin strokes: shrink the bevel until the inset is valid
        shell = rings[0] + dirs[0] * bevel
        holes = [r + d * bevel for r, d in zip(rings[1:], dirs[1:], strict=True)]
        inset_poly = Polygon(shell, holes)
        if inset_poly.is_valid and inset_poly.area > 0.0 and len(inset_poly.interiors) == len(holes):
            break
        bevel *= 0.78
    th = np.linspace(0, np.pi / 2, steps + 1)
    inset = bevel * (1 - np.cos(th))
    zz = (depth / 2 - bevel) + bevel * np.sin(th)
    layers = [(inset[j], -zz[j]) for j in range(steps, -1, -1)] + [(inset[j], zz[j]) for j in range(steps + 1)]
    n_pts = sum(len(r) for r in rings)
    offs = np.cumsum([0] + [len(r) for r in rings])
    pos = []
    for ins, z in layers:
        for r, d in zip(rings, dirs, strict=True):
            pos.append(np.column_stack([r + d * ins, np.full(len(r), z)]))
    pos = np.concatenate(pos)
    tris: list[tuple[int, int, int]] = []
    for li in range(len(layers) - 1):
        for ci, r in enumerate(rings):
            m = len(r)
            for k in range(m):
                k1 = (k + 1) % m
                A, B = li * n_pts + offs[ci] + k, li * n_pts + offs[ci] + k1
                C, D = (li + 1) * n_pts + offs[ci] + k, (li + 1) * n_pts + offs[ci] + k1
                tris.append((A, B, C))
                tris.append((B, D, C))
    # caps: triangulate the inset rings once; reuse the ring vertices so the mesh stays closed
    flat = np.concatenate([r + d * inset[steps] for r, d in zip(rings, dirs, strict=True)]).astype(np.float32)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    cap = np.asarray(earcut.triangulate_float32(flat, ends), np.int64).reshape(-1, 3)
    front0, back0 = (len(layers) - 1) * n_pts, 0
    pa, pb, pc = flat[cap[:, 0]], flat[cap[:, 1]], flat[cap[:, 2]]
    signed = (pb[:, 0] - pa[:, 0]) * (pc[:, 1] - pa[:, 1]) - (pb[:, 1] - pa[:, 1]) * (pc[:, 0] - pa[:, 0])
    if signed.sum() < 0:                                       # earcut's winding is consistent: flip the whole cap
        cap = cap[:, [0, 2, 1]]
    for a, b, c in cap:                                        # (never per triangle: slivers have ambiguous sign)
        tris.append((front0 + a, front0 + b, front0 + c))
        tris.append((back0 + a, back0 + c, back0 + b))
    idx = np.asarray(tris, np.uint32)
    m = Mesh(pos.astype(np.float32), idx, smooth_normals(pos, idx))
    if m.signed_volume() < 0:
        m.idx = m.idx[:, [0, 2, 1]]
        m.nrm = smooth_normals(m.pos, m.idx)
    return m


def eye_anchor(geom: Polygon | MultiPolygon, min_span: float = 0.2) -> tuple[float, float, float]:
    """Where a pair of googly eyes sits on the glyph: the highest horizontal span that is wide enough, centred.
    Returns (x, y, eye_size) in the glyph's normalised units."""
    from shapely.geometry import LineString
    minx, miny, maxx, maxy = geom.bounds
    h = maxy - miny
    best = None
    for frac in np.linspace(0.84, 0.35, 26):
        y = miny + frac * h
        seg = geom.intersection(LineString([(minx - 1, y), (maxx + 1, y)]))
        parts = [seg] if seg.geom_type == "LineString" else [g for g in getattr(seg, "geoms", []) if g.geom_type == "LineString"]
        if not parts:
            continue
        s = max(parts, key=lambda g: g.length)
        if s.length >= min_span * max(h, 1e-9):
            x0, x1 = sorted((s.coords[0][0], s.coords[-1][0]))
            best = ((x0 + x1) / 2, y, s.length)
            break
    if best is None:
        c = geom.representative_point()
        best = (c.x, c.y, 0.2 * h)
    x, y, span = best
    return float(x), float(y), float(min(span * 0.5, 0.34 * h))


def letter_mesh(font_path: Path | str, ch: str, depth: float = 0.28, bevel: float = 0.05, steps: int = 4) -> Mesh | None:
    """A glyph as a 3D mesh: cap height = 1.0, centred on x, baseline at y = 0, extruded in z. Anchors hold the eye
    position ('eye', 'eye_size'). None when the font lacks the glyph."""
    font_path = str(font_path)
    geom = glyph_geometry(font_path, ch)
    if geom is None:
        return None
    s = 1.0 / cap_height(font_path)
    minx, _miny, maxx, _maxy = geom.bounds
    from shapely import affinity
    g = affinity.scale(affinity.translate(geom, -(minx + maxx) / 2, 0), s, s, origin=(0, 0))
    polys = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
    meshes = [extrude_polygon(p, depth, bevel, steps) for p in polys if p.area > 1e-5]
    if not meshes:
        return None
    from engine.geom.mesh import merge
    m = merge(meshes)
    ex, ey, es = eye_anchor(g)
    m.anchors["eye"] = np.array([ex, ey, depth / 2], np.float32)
    m.anchors["eye_size"] = np.array([es, 0, 0], np.float32)
    return m
