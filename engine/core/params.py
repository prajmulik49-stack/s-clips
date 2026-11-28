"""``P(range, name)``: the only way a creative number enters the engine (spec v3 section 0).

* Outside a build context ``P(...)`` returns a ``Param`` *descriptor* - this is how genome specs (macro/meso parameters that
  the uniqueness engine selects with maximin) are declared:  ``Spec([P((0.8, 1.4), "height"), P(["a", "b"], "kind")])``.
* Inside ``build_context(node, log)`` ``P(...)`` **samples a fresh value** from that node's per-name stream and logs it to the
  variation report - this is micro variation (per-vertex noise seeds, per-part jitter, colour micro-shifts, bevel radii...).

Forms:  P((lo, hi), name)            float in [lo, hi)
        P((lo, hi), name, integer=True)   int in [lo, hi]
        P([a, b, c], name)           categorical
        P.hue([(a, b[, weight]), ...], name)   hue in turns, from weighted arcs
        P.flag(name)                 boolean
A name used several times inside one context yields successive independent draws (jitter per part), each logged as ``name#k``.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass

import numpy as np

from engine.core.seedtree import Node
from engine.core.variation import ParamLog


@dataclass(frozen=True)
class Param:
    name: str
    kind: str                                      # f float | i int | c choice | h hue | b bool
    lo: float = 0.0
    hi: float = 1.0
    choices: tuple = ()
    arcs: tuple = ((0.0, 1.0),)
    w: float = 1.0                                 # weight in the genome distance
    identity: bool = False

    def sample(self, rng: np.random.Generator, restrict=None):
        """One value. ``restrict`` narrows it (identity / word anchoring): (lo, hi) / list of choices / hue arcs, or a ``P``
        descriptor whose range / choices / arcs are used."""
        if isinstance(restrict, Param):
            restrict = {"f": (restrict.lo, restrict.hi), "i": (restrict.lo, restrict.hi), "c": list(restrict.choices),
                        "h": list(restrict.arcs), "b": None}[restrict.kind]
        if self.kind == "f":
            lo, hi = restrict if restrict is not None else (self.lo, self.hi)
            return float(rng.uniform(lo, hi))
        if self.kind == "i":
            lo, hi = restrict if restrict is not None else (self.lo, self.hi)
            return int(rng.integers(int(lo), int(hi) + 1))
        if self.kind == "c":
            ch = list(restrict) if restrict is not None else list(self.choices)
            return ch[int(rng.integers(0, len(ch)))]
        if self.kind == "h":
            arcs = restrict if restrict is not None else self.arcs
            w = np.array([(a[2] if len(a) > 2 else max(a[1] - a[0], 1e-6)) for a in arcs], np.float64)
            a = arcs[int(rng.choice(len(arcs), p=w / w.sum()))]
            return float(rng.uniform(a[0], a[1]) % 1.0)
        if restrict is None:
            return bool(rng.integers(0, 2))
        if isinstance(restrict, (list, tuple)):
            return bool(restrict[int(rng.integers(0, len(restrict)))])
        return bool(restrict)


class BuildCtx:
    def __init__(self, node: Node, log: ParamLog | None, prefix: str = ""):
        self.node, self.log, self.prefix = node, log, prefix
        self.counts: dict[str, int] = {}

    def draw(self, p: Param):
        key = self.prefix + p.name
        v = p.sample(self.node.stream(key))
        k = self.counts.get(key, 0)
        self.counts[key] = k + 1
        if self.log is not None:
            self.log.record(f"{self.node.path}/{key}" + (f"#{k}" if k else ""), v)
        return v


_CTX: contextvars.ContextVar[BuildCtx | None] = contextvars.ContextVar("abc_build_ctx", default=None)


@contextlib.contextmanager
def build_context(node: Node, log: ParamLog | None = None, prefix: str = ""):
    tok = _CTX.set(BuildCtx(node, log, prefix))
    try:
        yield _CTX.get()
    finally:
        _CTX.reset(tok)


def current() -> BuildCtx | None:
    return _CTX.get()


def _make(spec, name: str, w: float, integer: bool, identity: bool) -> Param:
    if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(x, (int, float)) for x in spec):
        lo, hi = spec
        return Param(name, "i" if integer else "f", float(lo), float(hi), w=w, identity=identity)
    return Param(name, "c", choices=tuple(spec), w=w, identity=identity)


class _PFactory:
    def __call__(self, spec, name: str, *, w: float = 1.0, integer: bool = False, identity: bool = False):
        p = _make(spec, name, w, integer, identity)
        ctx = _CTX.get()
        return ctx.draw(p) if ctx is not None else p

    def hue(self, arcs, name: str, *, w: float = 1.5):
        p = Param(name, "h", arcs=tuple(tuple(a) for a in arcs), w=w)
        ctx = _CTX.get()
        return ctx.draw(p) if ctx is not None else p

    def flag(self, name: str, *, w: float = 0.7):
        p = Param(name, "b", w=w)
        ctx = _CTX.get()
        return ctx.draw(p) if ctx is not None else p


P = _PFactory()
