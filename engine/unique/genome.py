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

Genome = dict


@dataclass(frozen=True)
class Param:
    name: str
    kind: str                                   # f | c | h | b
    lo: float = 0.0
    hi: float = 1.0
    choices: tuple = ()
    arcs: tuple = ((0.0, 1.0),)                 # hue families as (start, end) in turns; end may exceed 1 (wraps)
    w: float = 1.0
    identity: bool = False                      # identity parameters keep the object recognisable (documentation + tests)


def F(name: str, lo: float, hi: float, w: float = 1.0) -> Param:
    return Param(name, "f", lo, hi, w=w)


def C(name: str, choices, w: float = 1.0) -> Param:
    return Param(name, "c", choices=tuple(choices), w=w)


def H(name: str, arcs=((0.0, 1.0),), w: float = 1.5) -> Param:
    return Param(name, "h", arcs=tuple(arcs), w=w)


def B(name: str, w: float = 0.7) -> Param:
    return Param(name, "b", w=w)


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

    @property
    def dim(self) -> int:
        return len(self.params)

    def __getitem__(self, name: str) -> Param:
        return self.params[self.names.index(name)]


# ───────────────────────── sampling ─────────────────────────
def _hue_from_arcs(rng: np.random.Generator, arcs) -> float:
    """Arcs are (start, end) or (start, end, weight); without a weight the arc's width is its weight, so a small
    'natural colour' arc can be given a big weight next to a full-circle 'toy colour' arc."""
    w = np.array([(a[2] if len(a) > 2 else max(a[1] - a[0], 1e-6)) for a in arcs], np.float64)
    a = arcs[int(rng.choice(len(arcs), p=w / w.sum()))]
    return float(rng.uniform(a[0], a[1]) % 1.0)


def sample(spec: Spec, rng: np.random.Generator, restrict: dict | None = None) -> Genome:
    """Draw a genome. ``restrict`` narrows parameters (identity / word constraints): name -> (lo, hi) for f,
    a list of allowed choices for c, a list of (start, end) arcs for h."""
    restrict = restrict or {}
    g: Genome = {}
    for p in spec.params:                       # fixed draw order = deterministic
        r = restrict.get(p.name)
        if p.kind == "f":
            lo, hi = (r if r is not None else (p.lo, p.hi))
            g[p.name] = float(rng.uniform(lo, hi))
        elif p.kind == "c":
            ch = list(r) if r is not None else list(p.choices)
            g[p.name] = ch[int(rng.integers(0, len(ch)))]
        elif p.kind == "h":
            g[p.name] = _hue_from_arcs(rng, r if r is not None else p.arcs)
        else:
            if r is None:
                g[p.name] = bool(rng.random() < 0.5)
            elif isinstance(r, (list, tuple)):
                g[p.name] = bool(r[int(rng.integers(0, len(r)))])
            else:
                g[p.name] = bool(r)
    return g


# ───────────────────────── vectors + distance ─────────────────────────
def encode(spec: Spec, g: Genome) -> np.ndarray:
    v = np.empty(spec.dim, np.float64)
    for i, p in enumerate(spec.params):
        x = g[p.name]
        if p.kind == "f":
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
        elif p.kind == "c":
            g[p.name] = p.choices[int(round(v[i]))]
        elif p.kind == "h":
            g[p.name] = float(v[i])
        else:
            g[p.name] = bool(v[i] > 0.5)
    return g


def distances(spec: Spec, v: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Normalised Gower distance from vector ``v`` to every row of ``mat`` (N, D) -> (N,)."""
    mat = np.atleast_2d(mat)
    d = np.abs(mat - v[None, :])
    is_h = spec.kinds == "h"
    is_cat = (spec.kinds == "c") | (spec.kinds == "b")
    d[:, is_h] = np.minimum(d[:, is_h], 1.0 - d[:, is_h]) * 2.0
    d[:, is_cat] = (d[:, is_cat] > 0.5).astype(np.float64)
    return (d * spec.weights[None, :]).sum(1) / spec.weights.sum()


def distance(spec: Spec, a: Genome, b: Genome) -> float:
    return float(distances(spec, encode(spec, a), encode(spec, b)[None, :])[0])


def describe(spec: Spec, g: Genome) -> str:
    parts = []
    for p in spec.params:
        x = g[p.name]
        if p.kind == "f":
            parts.append(f"{p.name}={x:.2f}")
        elif p.kind == "h":
            parts.append(f"{p.name}={x * 360:.0f}deg")
        else:
            parts.append(f"{p.name}={x}")
    return " ".join(parts)


# ───────────────────────── maximin ─────────────────────────
def maximin(spec: Spec, candidates: list[Genome], history: np.ndarray | None) -> tuple[Genome, float]:
    """Pick the candidate whose *minimum* distance to every previously used genome is the largest. With no history
    the first candidate wins (distance 1.0). Returns (genome, min distance)."""
    if history is None or len(history) == 0:
        return candidates[0], 1.0
    best, best_d = candidates[0], -1.0
    for g in candidates:
        d = float(distances(spec, encode(spec, g), history).min())
        if d > best_d:
            best, best_d = g, d
    return best, best_d
