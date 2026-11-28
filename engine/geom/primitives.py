"""Parametric primitives (pure numpy): lathe, superellipsoid, capsule, rounded_box, tube sweep, noise displacement.

All closed primitives are watertight (poles are single vertices, the seam is shared) and wound outward, so
``Mesh.is_closed_manifold()`` holds and ``signed_volume() > 0`` - both are unit-tested.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from engine.geom.mesh import Mesh, smooth_normals

EPS = 1e-6


def rings_to_mesh(rings: list[np.ndarray], closed_u: bool = True) -> Mesh:
    """Rings listed bottom->top. A ring is an (S, 3) array, or a single (3,) point (a pole). Neighbouring rings are
    stitched with outward-facing triangles; angle increases with the ring index around +Y (x = cos, z = sin)."""
    verts: list[np.ndarray] = []
    starts: list[tuple[int, int]] = []              # (first vertex index, count)
    total = 0
    for r in rings:
        r = np.asarray(r, np.float64)
        if r.ndim == 1:
            r = r[None, :]
        starts.append((total, len(r)))
        verts.append(r)
        total += len(r)
    pos = np.concatenate(verts)
    tris: list[tuple[int, int, int]] = []
    for k in range(len(rings) - 1):
        (a0, an), (b0, bn) = starts[k], starts[k + 1]
        if an == 1 and bn == 1:
            continue
        if an == 1:                                   # bottom pole -> ring
            for s in range(bn):
                tris.append((a0, b0 + s, b0 + (s + 1) % bn))
        elif bn == 1:                                 # ring -> top pole
            for s in range(an):
                tris.append((a0 + s, b0, a0 + (s + 1) % an))
        else:
            assert an == bn, "rings must have the same segment count"
            for s in range(an):
                s1 = (s + 1) % an
                A, B, C, D = a0 + s, a0 + s1, b0 + s, b0 + s1
                tris.append((A, C, B))
                tris.append((B, C, D))
    idx = np.asarray(tris, np.uint32)
    return Mesh(pos.astype(np.float32), idx, smooth_normals(pos, idx))


def lathe(profile: np.ndarray, segments: int = 48, cap_ends: bool = True) -> Mesh:
    """Revolve a profile of (radius, y) points (bottom -> top) around the Y axis. Points with radius ~0 become single
    pole vertices; open ends with radius > 0 are closed by flat caps when ``cap_ends``."""
    prof = np.asarray(profile, np.float64)
    prof = prof.copy()
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rings: list[np.ndarray] = []
    if cap_ends and prof[0, 0] > EPS:
        rings.append(np.array([0.0, prof[0, 1], 0.0]))
    for r, y in prof:
        if r < EPS:
            rings.append(np.array([0.0, y, 0.0]))
        else:
            rings.append(np.stack([r * np.cos(ang), np.full(segments, y), r * np.sin(ang)], 1))
    if cap_ends and prof[-1, 0] > EPS:
        rings.append(np.array([0.0, prof[-1, 1], 0.0]))
    return rings_to_mesh(rings)


def _spow(x: np.ndarray, e: float) -> np.ndarray:
    return np.sign(x) * np.abs(x) ** e


def superellipsoid(a: float, b: float, c: float, e1: float = 1.0, e2: float = 1.0, n_lat: int = 24,
                   n_lon: int = 36) -> Mesh:
    """Half-extents (a, b, c). e = 1 -> ellipsoid, e < 1 -> boxier, e > 1 -> pinched (a diamond for e = 2)."""
    n_lat += (n_lat + 1) % 2                                    # odd -> an equator ring exists (exact y/x/z extremes)
    n_lon += (-n_lon) % 4                                       # multiple of 4 -> samples at the +-x and +-z axes
    v = np.linspace(-np.pi / 2, np.pi / 2, n_lat + 2)[1:-1]
    u = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    rings: list[np.ndarray] = [np.array([0.0, -b, 0.0])]
    for vv in v:
        cv, sv = _spow(np.cos(vv), e1), _spow(np.sin(vv), e1)
        x = a * cv * _spow(np.cos(u), e2)
        z = c * cv * _spow(np.sin(u), e2)
        rings.append(np.stack([x, np.full(n_lon, b * sv), z], 1))
    rings.append(np.array([0.0, b, 0.0]))
    return rings_to_mesh(rings)


def sphere(r: float = 1.0, n_lat: int = 20, n_lon: int = 32) -> Mesh:
    return superellipsoid(r, r, r, 1.0, 1.0, n_lat, n_lon)


def rounded_box(w: float, h: float, d: float, roundness: float = 0.25, n: int = 28) -> Mesh:
    """Box with soft edges (full extents w, h, d); roundness 0 (nearly sharp) .. 1 (an ellipsoid)."""
    e = float(np.clip(0.12 + 0.88 * roundness, 0.12, 1.0))
    return superellipsoid(w / 2, h / 2, d / 2, e, e, n, n + 8)


def capsule(radius: float, length: float, n_seg: int = 28, n_ring: int = 10) -> Mesh:
    """Cylinder of ``length`` between two hemispheres, axis along Y, centred at the origin (total height length+2r)."""
    length = max(length, 1e-3)
    lower = [(radius * np.cos(t), -length / 2 + radius * np.sin(t)) for t in np.linspace(-np.pi / 2, 0, n_ring)]
    upper = [(radius * np.cos(t), length / 2 + radius * np.sin(t)) for t in np.linspace(0, np.pi / 2, n_ring)]
    return lathe(np.asarray(lower + upper), n_seg, cap_ends=False)


def _frames(path: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel-transport frames (tangent, normal, binormal) along a polyline."""
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), EPS)
    ref = np.array([0.0, 0.0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(t[0], ref)
    n0 /= np.linalg.norm(n0)
    ns, bs = [n0], [np.cross(t[0], n0)]
    for i in range(1, len(path)):
        axis = np.cross(t[i - 1], t[i])
        s = np.linalg.norm(axis)
        n = ns[-1]
        if s > 1e-9:
            axis /= s
            ang = np.arctan2(s, np.dot(t[i - 1], t[i]))
            n = n * np.cos(ang) + np.cross(axis, n) * np.sin(ang) + axis * np.dot(axis, n) * (1 - np.cos(ang))
        n = n - t[i] * np.dot(n, t[i])
        n /= np.linalg.norm(n)
        ns.append(n)
        bs.append(np.cross(t[i], n))
    return t, np.asarray(ns), np.asarray(bs)


def tube(path: np.ndarray, radius: float | Callable[[float], float] | np.ndarray = 0.1, segments: int = 16) -> Mesh:
    """Sweep a circle along ``path`` (K, 3). ``radius`` may be a number, an array (K,) or a function of u in 0..1.
    The two ends are closed by pole vertices (rounded tips when the radius tapers to 0)."""
    path = np.asarray(path, np.float64)
    K = len(path)
    u = np.linspace(0, 1, K)
    if callable(radius):
        rad = np.array([radius(x) for x in u], np.float64)
    elif np.ndim(radius) == 0:
        rad = np.full(K, float(radius))
    else:
        rad = np.asarray(radius, np.float64)
    t, n, b = _frames(path)
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rings: list[np.ndarray] = []
    first_pole = rad[0] <= EPS
    last_pole = rad[-1] <= EPS
    if not first_pole:
        rings.append(path[0] - t[0] * 1e-4)                    # flat-ish cap: a pole just behind the first ring
    for i in range(K):
        if (i == 0 and first_pole) or (i == K - 1 and last_pole):
            rings.append(path[i])
        else:
            rings.append(path[i] + rad[i] * (np.cos(ang)[:, None] * n[i] + np.sin(ang)[:, None] * b[i]))
    if not last_pole:
        rings.append(path[-1] + t[-1] * 1e-4)
    m = rings_to_mesh(rings)
    if m.signed_volume() < 0:                                   # winding depends on the path direction
        m.idx = m.idx[:, [0, 2, 1]]
        m.nrm = smooth_normals(m.pos, m.idx)
    return m


# ───────────────────────── noise displacement ─────────────────────────
def value_noise3(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth 3-D value noise in [-1, 1] for points (N, 3) (hashed lattice + smoothstep trilinear interpolation)."""
    p = np.asarray(p, np.float64)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)

    def h(ix, iy, iz):
        n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        n ^= n >> 16
        return (n & 0xFFFF) / 32767.5 - 1.0

    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                     * (f[:, 2] if dz else 1 - f[:, 2]))
                out = out + w * h(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
    return out


def noise_displace(mesh: Mesh, freq: float, amp: float, seed: int = 0) -> Mesh:
    """Push vertices along their normals by smooth noise (lumpy fruit, rough rock, dents). Keeps the topology."""
    mesh.with_normals()
    d = value_noise3(mesh.pos * freq, seed)[:, None] * amp
    out = Mesh(mesh.pos + mesh.nrm * d, mesh.idx.copy(), None, None if mesh.col is None else mesh.col.copy(),
               dict(mesh.anchors))
    out.nrm = smooth_normals(out.pos, out.idx)
    return out
