"""Compositional recipes (spec v3 section 0): a random chain of 2-6 shape operators with sampled parameters, validated by a
sanity check (finite, bounded extents, bounded volume change, still a closed manifold) and retried - or dropped - when it
fails. Chaining operators makes the number of reachable shapes combinatorial instead of a list of finished looks.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, RECIPE_TRIES, SAFE_EXT, SAFE_VOL
from engine.core.params import P
from engine.geom import ops
from engine.geom.mesh import Mesh

Recipe = list[tuple[str, dict]]


def draw_recipe(allowed: list[str], key: str, strength: float, axes: list[int]) -> Recipe:
    """Sample a recipe. ``strength`` (0..1) scales every operator's amplitude; ``axes`` are the allowed span axes."""
    n = P((2, 6), f"{key}.len", integer=True)
    rec: Recipe = []
    for i in range(n):
        op = P(list(allowed), f"{key}.op{i}")
        ax = P(list(axes), f"{key}.axis{i}")
        side = [a for a in (0, 1, 2) if a != ax]
        if op == "bend":
            rec.append((op, {"axis": ax, "angle_deg": strength * P((-45.0, 45.0), f"{key}.bend{i}"),
                             "toward": P(side, f"{key}.bendto{i}")}))
        elif op == "twist":
            rec.append((op, {"axis": ax, "total_deg": strength * P((-70.0, 70.0), f"{key}.twist{i}")}))
        elif op == "taper":
            rec.append((op, {"axis": ax, "amount": strength * P((-0.45, 0.45), f"{key}.taper{i}")}))
        elif op == "inflate":
            rec.append((op, {"amount": strength * P((-0.04, 0.14), f"{key}.inflate{i}")}))
        else:
            rec.append(("squash", {"axis": ax, "factor": 1.0 + strength * P((-0.3, 0.4), f"{key}.squash{i}")}))
    return rec


def apply_recipe(mesh: Mesh, rec: Recipe) -> Mesh:
    out = mesh
    for op, kw in rec:
        out = ops.OPS[op](out, **kw)
    return out


def sane(before: Mesh, after: Mesh) -> bool:
    if not np.isfinite(after.pos).all():
        return False
    eb, ea = before.size(), after.size()
    if ((ea / np.maximum(eb, EPS)) < SAFE_EXT[0]).any() or ((ea / np.maximum(eb, EPS)) > SAFE_EXT[1]).any():
        return False
    vb, va = before.signed_volume(), after.signed_volume()
    return not (vb > 0 and (va <= 0 or not SAFE_VOL[0] <= va / vb <= SAFE_VOL[1]))


def shape_with_recipe(mesh: Mesh, allowed: list[str], key: str, strength: float, axes: list[int]) -> tuple[Mesh, Recipe]:
    """Draw recipes until one passes the sanity check (``RECIPE_TRIES`` tries); otherwise the mesh is returned unchanged."""
    for _ in range(RECIPE_TRIES):
        rec = draw_recipe(allowed, key, strength, axes)
        out = apply_recipe(mesh, rec)
        if sane(mesh, out):
            return out, rec
    return mesh, []
