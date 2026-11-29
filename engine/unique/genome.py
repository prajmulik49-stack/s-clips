"""Genomes: a typed parameter vector per grammar (spec v3 section 1).

Parameter kinds
  f  continuous in [lo, hi]        distance |a-b| / (hi-lo)
  c  categorical (choices)         distance 0 / 1
  h  hue on the colour circle      circular distance, scaled so opposite hues = 1; ``arcs`` = allowed hue families
  b  boolean                       distance 0 / 1
``distance`` is the normalised Gower distance (weighted mean of per-parameter distances, 0..1).
Everything is numpy; histories of 10k genomes per word are compared in one vectorised call.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.core.params import P, Param  # noqa: F401  (P / Param are the single way to declare parameters)

Genome = dict


@dataclass
class Spec:
    params: list[Param]
    names: list[str] = field(init=False)
    kinds: np.ndarray = field(init=False)
    weights: np.ndarray = field(init=False)
    lo: np.ndarray = field(init=False)
    span: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.names = [p.name for p in self.params]
        self.kinds = np.array([p.kind for p in self.params])
        self.weights = np.array([p.w for p in self.params], np.float64)
        self.lo = np.array([p.lo for p in self.params], np.float64)
        self.span = np.array([max(p.hi - p.lo, 1e-9) for p in self.params], np.float64)
        self.i_h = np.flatnonzero(self.kinds == "h")                                  # column groups for the Gower distance
        self.i_cat = np.flatnonzero((self.kinds == "c") | (self.kinds == "b"))
        self.i_num = np.flatnonzero((self.kinds == "f") | (self.kinds == "i"))
        self.w_h, self.w_cat, self.w_num = self.weights[self.i_h], self.weights[self.i_cat], self.weights[self.i_num]
        self.w_total = float(self.weights.sum())

    @property
    def dim(self) -> int:
        return len(self.params)

    def __getitem__(self, name: str) -> Param:
        return self.params[self.names.index(name)]


# ───────────────────────── sampling ─────────────────────────
def sample(spec: Spec, rng: np.random.Generator, restrict: dict | None = None) -> Genome:
    """Draw a genome. ``restrict`` narrows parameters (identity / word constraints): name -> (lo, hi) for f/i, a list of
    allowed choices for c, a list of (start, end[, weight]) arcs for h, a bool or list of bools for b.
    Two uniform vectors are drawn at once (one call each) and mapped to every parameter, so a genome costs two RNG calls, not one per parameter."""
    restrict = restrict or {}
    u = rng.random((2, spec.dim))
    g: Genome = {}
    for i, p in enumerate(spec.params):
        r = restrict.get(p.name)
        if isinstance(r, Param):
            r = {"f": (r.lo, r.hi), "i": (r.lo, r.hi), "c": list(r.choices), "h": list(r.arcs), "b": None}[r.kind]
        k = p.kind
        if k == "f":
            lo, hi = r if r is not None else (p.lo, p.hi)
            g[p.name] = float(lo + (hi - lo) * u[0, i])
        elif k == "i":
            lo, hi = (int(r[0]), int(r[1])) if r is not None else (int(p.lo), int(p.hi))
            g[p.name] = min(lo + int(u[0, i] * (hi - lo + 1)), hi)
        elif k == "c":
            ch = r if r is not None else p.choices
            g[p.name] = ch[min(int(u[0, i] * len(ch)), len(ch) - 1)]
        elif k == "h":
            arcs = r if r is not None else p.arcs
            w = np.array([(a[2] if len(a) > 2 else max(a[1] - a[0], 1e-6)) for a in arcs], np.float64)
            a = arcs[min(int(np.searchsorted(np.cumsum(w) / w.sum(), u[0, i], side="right")), len(arcs) - 1)]
            g[p.name] = float((a[0] + (a[1] - a[0]) * u[1, i]) % 1.0)
        elif r is None:
            g[p.name] = bool(u[0, i] < 0.5)
        elif isinstance(r, (list, tuple)):
            g[p.name] = bool(r[min(int(u[0, i] * len(r)), len(r) - 1)])
        else:
            g[p.name] = bool(r)
    return g


# ───────────────────────── vectors + distance ─────────────────────────
def encode(spec: Spec, g: Genome) -> np.ndarray:
    v = np.empty(spec.dim, np.float64)
    for i, p in enumerate(spec.params):
        x = g[p.name]
        if p.kind in ("f", "i"):
            v[i] = (float(x) - p.lo) / (p.hi - p.lo if p.hi > p.lo else 1.0)
        elif p.kind == "c":
            v[i] = p.choices.index(x)
        elif p.kind == "h":
            v[i] = float(x) % 1.0
        else:
            v[i] = 1.0 if x else 0.0
    return v


def decode(spec: Spec, v: np.ndarray) -> Genome:
    g: Genome = {}
    for i, p in enumerate(spec.params):
        if p.kind == "f":
            g[p.name] = float(v[i]) * (p.hi - p.lo) + p.lo
        elif p.kind == "i":
            g[p.name] = int(round(float(v[i]) * (p.hi - p.lo) + p.lo))
        elif p.kind == "c":
            g[p.name] = p.choices[int(round(v[i]))]
        elif p.kind == "h":
            g[p.name] = float(v[i])
        else:
            g[p.name] = bool(v[i] > 0.5)
    return g


def distances(spec: Spec, v: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Normalised Gower distance from vector ``v`` to every row of ``mat`` (N, D) -> (N,). Computed per column group (numeric / hue /
    categorical) so no (N, D) temporary is rewritten in place."""
    mat = np.atleast_2d(mat)
    out = np.zeros(len(mat))
    if spec.i_num.size:
        out += np.abs(mat[:, spec.i_num] - v[spec.i_num]) @ spec.w_num
    if spec.i_h.size:
        d = np.abs(mat[:, spec.i_h] - v[spec.i_h])
        out += (np.minimum(d, 1.0 - d) * 2.0) @ spec.w_h
    if spec.i_cat.size:
        out += (np.abs(mat[:, spec.i_cat] - v[spec.i_cat]) > 0.5).astype(np.float64) @ spec.w_cat
    return out / spec.w_total


def distance(spec: Spec, a: Genome, b: Genome) -> float:
    return float(distances(spec, encode(spec, a), encode(spec, b)[None, :])[0])


def describe(spec: Spec, g: Genome) -> str:
    parts = []
    for p in spec.params:
        x = g[p.name]
        if p.kind in ("f", "i"):
            parts.append(f"{p.name}={float(x):.2f}")
        elif p.kind == "h":
            parts.append(f"{p.name}={x * 360:.0f}deg")
        else:
            parts.append(f"{p.name}={x}")
    return " ".join(parts)


# ───────────────────────── maximin ─────────────────────────
def min_distances(spec: Spec, V: np.ndarray, mat: np.ndarray, chunk: int = 8000) -> np.ndarray:
    """For each row of ``V`` (K, D) the minimum Gower distance to the rows of ``mat`` (N, D) -> (K,). Column by column over a transposed float32
    copy of the history, all K candidates at once ((K, N) accumulator): about 6x faster than K calls of ``distances`` for a 2,000-row history."""
    mat = np.atleast_2d(mat)
    Vt = np.atleast_2d(V).astype(np.float32).T
    out = np.full(Vt.shape[1], np.inf, np.float32)
    for s0 in range(0, len(mat), chunk):
        ht = np.ascontiguousarray(mat[s0:s0 + chunk].T.astype(np.float32))
        d = np.zeros((Vt.shape[1], ht.shape[1]), np.float32)
        for i, w in zip(spec.i_num, spec.w_num.astype(np.float32), strict=True):
            d += w * np.abs(ht[i][None, :] - Vt[i][:, None])
        for i, w in zip(spec.i_h, spec.w_h.astype(np.float32), strict=True):
            x = np.abs(ht[i][None, :] - Vt[i][:, None])
            d += (2.0 * w) * np.minimum(x, 1.0 - x)
        for i, w in zip(spec.i_cat, spec.w_cat.astype(np.float32), strict=True):
            d += w * (np.abs(ht[i][None, :] - Vt[i][:, None]) > 0.5)
        out = np.minimum(out, d.min(axis=1))
    return out.astype(np.float64) / spec.w_total


def maximin(spec: Spec, candidates: list[Genome], history: np.ndarray | None) -> tuple[Genome, float]:
    """Pick the candidate whose *minimum* distance to every previously used genome is the largest. With no history
    the first candidate wins (distance 1.0). Returns (genome, min distance)."""
    if history is None or len(history) == 0:
        return candidates[0], 1.0
    V = np.stack([encode(spec, g) for g in candidates])
    d = min_distances(spec, V, history)
    k = int(np.argmax(d))
    return candidates[k], float(d[k])
