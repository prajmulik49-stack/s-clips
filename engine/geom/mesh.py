"""Mesh container + core operations (pure numpy; no GL, no files).

A Mesh is indexed triangles with per-vertex position, normal and RGBA colour. Everything lives in RAM for one video
and is discarded (spec v3: nothing persistent). Winding is counter-clockwise seen from outside.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh:
    pos: np.ndarray                      # (N, 3) float32
    idx: np.ndarray                      # (M, 3) uint32
    nrm: np.ndarray | None = None        # (N, 3) float32; None -> computed on demand
    col: np.ndarray | None = None        # (N, 4) float32 RGBA 0..1; None -> white
    anchors: dict[str, np.ndarray] = field(default_factory=dict)   # named points (e.g. "head", "eye_l")

    def __post_init__(self) -> None:
        self.pos = np.ascontiguousarray(self.pos, np.float32)
        self.idx = np.ascontiguousarray(self.idx, np.uint32).reshape(-1, 3)
        if self.nrm is not None:
            self.nrm = np.ascontiguousarray(self.nrm, np.float32)
        if self.col is not None:
            self.col = np.ascontiguousarray(self.col, np.float32)

    # ── basics ──────────────────────────────────────────────────────────────
    @property
    def n_vertices(self) -> int:
        return len(self.pos)

    @property
    def n_triangles(self) -> int:
        return len(self.idx)

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        return self.pos.min(0), self.pos.max(0)

    def size(self) -> np.ndarray:
        lo, hi = self.bbox()
        return hi - lo

    def copy(self) -> Mesh:
        return Mesh(self.pos.copy(), self.idx.copy(), None if self.nrm is None else self.nrm.copy(),
                    None if self.col is None else self.col.copy(), {k: v.copy() for k, v in self.anchors.items()})

    def with_normals(self) -> Mesh:
        if self.nrm is None:
            self.nrm = smooth_normals(self.pos, self.idx)
        return self

    def colored(self, rgba) -> Mesh:
        """Uniform vertex colour (r, g, b[, a]) in 0..1."""
        c = np.asarray(rgba, np.float32)
        if c.shape[-1] == 3:
            c = np.append(c, 1.0)
        self.col = np.tile(c.astype(np.float32), (self.n_vertices, 1))
        return self

    def colors(self) -> np.ndarray:
        return self.col if self.col is not None else np.ones((self.n_vertices, 4), np.float32)

    # ── analysis used by the tests and the uniqueness engine ────────────────
    def signed_volume(self) -> float:
        p = self.pos.astype(np.float64)
        a, b, c = p[self.idx[:, 0]], p[self.idx[:, 1]], p[self.idx[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def area(self) -> float:
        p = self.pos.astype(np.float64)
        a, b, c = p[self.idx[:, 0]], p[self.idx[:, 1]], p[self.idx[:, 2]]
        return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())

    def edge_counts(self) -> dict[tuple[int, int], int]:
        """Directed-edge multiset: for a closed, consistently wound manifold every directed edge appears once and its
        reverse appears once."""
        e = np.concatenate([self.idx[:, [0, 1]], self.idx[:, [1, 2]], self.idx[:, [2, 0]]])
        out: dict[tuple[int, int], int] = {}
        for a, b in e.tolist():
            out[(a, b)] = out.get((a, b), 0) + 1
        return out

    def is_closed_manifold(self) -> bool:
        ec = self.edge_counts()
        return all(v == 1 and (b, a) in ec and ec[(b, a)] == 1 for (a, b), v in ec.items())


# ───────────────────────── normals ─────────────────────────
def face_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    p = pos.astype(np.float64)
    return np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])      # length = 2 * area


def smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals over the shared indices (no welding by position)."""
    fn = face_normals(pos, idx)
    n = np.zeros((len(pos), 3), np.float64)
    for k in range(3):
        np.add.at(n, idx[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(ln, 1e-12)).astype(np.float32)


# ───────────────────────── transforms ─────────────────────────
def transform(mesh: Mesh, m: np.ndarray) -> Mesh:
    """Apply a 4x4 (row-major, column-vector convention) transform; normals use the inverse transpose; a mirroring
    transform flips the winding so faces still point outwards."""
    m = np.asarray(m, np.float64)
    pos = mesh.pos.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    nrm = None
    if mesh.nrm is not None:
        nm = np.linalg.inv(m[:3, :3]).T
        nrm = mesh.nrm.astype(np.float64) @ nm.T
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    idx = mesh.idx.copy()
    if np.linalg.det(m[:3, :3]) < 0:
        idx = idx[:, [0, 2, 1]]
    anchors = {k: (np.append(v, 1.0) @ m.T)[:3] for k, v in mesh.anchors.items()}
    return Mesh(pos, idx, nrm, None if mesh.col is None else mesh.col.copy(), anchors)


def merge(meshes: list[Mesh]) -> Mesh:
    meshes = [m for m in meshes if m is not None and m.n_triangles]
    if not meshes:
        return Mesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32))
    pos, idx, nrm, col, off = [], [], [], [], 0
    anchors: dict[str, np.ndarray] = {}
    for m in meshes:
        m.with_normals()
        pos.append(m.pos)
        nrm.append(m.nrm)
        col.append(m.colors())
        idx.append(m.idx + off)
        off += m.n_vertices
        anchors.update(m.anchors)
    return Mesh(np.concatenate(pos), np.concatenate(idx), np.concatenate(nrm), np.concatenate(col), anchors)


def mirror_x(mesh: Mesh, keep_original: bool = True) -> Mesh:
    from engine.geom.xform import scale
    mir = transform(mesh.copy().with_normals(), scale(-1.0, 1.0, 1.0))
    return merge([mesh, mir]) if keep_original else mir


def instance(mesh: Mesh, transforms: list[np.ndarray]) -> Mesh:
    """Many copies of one mesh (e.g. wheels, spots, windows) merged into one."""
    return merge([transform(mesh, t) for t in transforms])
