"""Shape operators (spec v3 section 2): bend, twist, taper, inflate, squash/stretch, radial_repeat.

Pure numpy, no random numbers and no creative constants - a *recipe* (engine/creative/recipe.py) chains them with sampled
parameters. All operators except ``radial_repeat`` keep the triangle topology, so a closed manifold stays closed.
Axes are 0 (x), 1 (y), 2 (z).
"""
from __future__ import annotations

import numpy as np

from engine.geom.mesh import Mesh, merge, smooth_normals, transform
from engine.geom.xform import compose, rot, translate


def _point_anchors(mesh: Mesh) -> list[str]:
    """Anchors that are points in space (``*_size`` entries are scalars stored in a vector and are left alone)."""
    return [k for k in mesh.anchors if not k.endswith("_size")]


def _all(mesh: Mesh) -> np.ndarray:
    """Vertices followed by the point anchors, so an operator moves both consistently."""
    pts = [mesh.pos.astype(np.float64)] + [mesh.anchors[k].astype(np.float64)[None, :] for k in _point_anchors(mesh)]
    return np.concatenate(pts)


def _rebuilt(mesh: Mesh, pos_all: np.ndarray) -> Mesh:
    n = mesh.n_vertices
    anchors = {k: v.copy() for k, v in mesh.anchors.items()}
    for i, k in enumerate(_point_anchors(mesh)):
        anchors[k] = pos_all[n + i].astype(np.float32)
    out = Mesh(pos_all[:n].astype(np.float32), mesh.idx.copy(), None, None if mesh.col is None else mesh.col.copy(), anchors)
    out.nrm = smooth_normals(out.pos, out.idx)
    return out


def _span(mesh: Mesh, axis: int) -> tuple[float, float]:
    lo, hi = float(mesh.pos[:, axis].min()), float(mesh.pos[:, axis].max())
    return lo, max(hi - lo, 1e-9)


def bend(mesh: Mesh, axis: int, angle_deg: float, toward: int) -> Mesh:
    """Curve the mesh along ``axis`` by ``angle_deg`` in total, bending towards the ``toward`` axis (positive angle bends
    to +toward). The centre of the span stays put; offsets orthogonal to the arc keep their distance from it."""
    if abs(angle_deg) < 1e-6:
        return mesh.copy()
    p = _all(mesh)
    lo, span = _span(mesh, axis)
    mid = lo + span / 2
    alpha = np.radians(angle_deg)
    radius = span / alpha                                              # signed arc radius
    phi = (p[:, axis] - mid) / radius
    rho = radius - p[:, toward]                                        # distance from the bend centre
    out = p.copy()
    out[:, axis] = mid + rho * np.sin(phi)
    out[:, toward] = radius - rho * np.cos(phi)
    return _rebuilt(mesh, out)


def twist(mesh: Mesh, axis: int, total_deg: float) -> Mesh:
    """Rotate each slice around ``axis`` proportionally to its height (total twist over the whole span)."""
    if abs(total_deg) < 1e-6:
        return mesh.copy()
    p = _all(mesh)
    lo, span = _span(mesh, axis)
    ang = np.radians(total_deg) * ((p[:, axis] - lo) / span - 0.5)
    a, b = [i for i in range(3) if i != axis]
    c, s = np.cos(ang), np.sin(ang)
    out = p.copy()
    out[:, a] = p[:, a] * c - p[:, b] * s
    out[:, b] = p[:, a] * s + p[:, b] * c
    return _rebuilt(mesh, out)


def taper(mesh: Mesh, axis: int, amount: float) -> Mesh:
    """Scale the cross-section linearly along ``axis``: factor 1+amount at the top, 1-amount at the bottom (amount < 1)."""
    p = _all(mesh)
    lo, span = _span(mesh, axis)
    t = (p[:, axis] - lo) / span * 2.0 - 1.0
    f = np.clip(1.0 + amount * t, 0.08, None)
    out = p.copy()
    for i in range(3):
        if i != axis:
            out[:, i] = p[:, i] * f
    return _rebuilt(mesh, out)


def inflate(mesh: Mesh, amount: float) -> Mesh:
    """Push every vertex along its normal by ``amount`` x the mesh's mean half-size (puffy toys)."""
    mesh.with_normals()
    size = float(np.mean(mesh.size())) / 2.0
    disp = mesh.nrm.astype(np.float64) * amount * size
    pos_all = _all(mesh)
    pos_all[:mesh.n_vertices] += disp
    for i, k in enumerate(_point_anchors(mesh)):                       # an anchor moves with the surface point nearest to it
        d = np.linalg.norm(mesh.pos.astype(np.float64) - pos_all[mesh.n_vertices + i], axis=1)
        pos_all[mesh.n_vertices + i] += disp[int(np.argmin(d))]
    return _rebuilt(mesh, pos_all)


def squash(mesh: Mesh, axis: int, factor: float) -> Mesh:
    """Scale along ``axis`` by ``factor`` and the other two axes by 1/sqrt(factor) (volume-preserving squash/stretch),
    keeping the bottom of the span fixed."""
    p = _all(mesh)
    lo, _ = _span(mesh, axis)
    k = 1.0 / np.sqrt(max(factor, 1e-6))
    out = p.copy()
    for i in range(3):
        if i == axis:
            out[:, i] = lo + (p[:, i] - lo) * factor
        else:
            out[:, i] = p[:, i] * k
    return _rebuilt(mesh, out)


def radial_repeat(mesh: Mesh, n: int, axis: int = 1, offset: float = 0.0) -> Mesh:
    """``n`` copies rotated evenly around ``axis`` (petals, spokes, scallops, fans), each pushed ``offset`` outward."""
    name = "xyz"[axis]
    copies = []
    for k in range(max(int(n), 1)):
        d = {0: (1, 0, 0), 1: (0, 0, 1), 2: (1, 0, 0)}[axis]
        t = translate(*(offset * v for v in d))
        copies.append(transform(mesh, compose(rot(name, 360.0 * k / max(int(n), 1)), t)))
    return merge(copies)


OPS = {"bend": bend, "twist": twist, "taper": taper, "inflate": inflate, "squash": squash}
