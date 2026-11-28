"""Spec v3 section 6: generate N genomes per entity type (default 200) by maximin selection and report how far apart they are
(min and mean pairwise Gower distance) against plain random draws. Pure genome level - nothing is rendered.

    PYTHONPATH=. python tools/variation_stats.py [--n 200]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog.grammars.animal_toy  # noqa: E402,F401
import catalog.grammars.fruit_round  # noqa: E402,F401
import catalog.grammars.object_lathe  # noqa: E402,F401
import catalog.grammars.vehicle  # noqa: E402,F401
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.creative.camera import CAMERA_SPEC  # noqa: E402
from engine.creative.letters import letter_spec  # noqa: E402
from engine.creative.motion import MOTION_SPEC  # noqa: E402
from engine.creative.stage import STAGE_SPEC  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.geom.legibility import legible_fonts  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from engine.unique.store import choose  # noqa: E402

OBJECTS = [("apple", "fruit_round"), ("cat", "animal_toy"), ("bus", "vehicle"), ("ball", "object_lathe"), ("banana", "fruit_round"),
           ("elephant", "animal_toy")]


def pairwise(spec: G.Spec, vs: np.ndarray) -> tuple[float, float]:
    d = np.concatenate([G.distances(spec, vs[i], vs[i + 1:]) for i in range(len(vs) - 1)])
    mins = np.array([G.distances(spec, vs[i], np.delete(vs, i, 0)).min() for i in range(len(vs))])
    return float(mins.min()), float(d.mean())


def run_set(name: str, spec: G.Spec, restrict: dict | None, n: int, seed: int, k: int = 8) -> dict:
    tree = SeedTree(seed)
    node = tree.node(f"stats/{name}")
    hist = np.zeros((0, spec.dim))
    for i in range(n):
        g, _d = choose(spec, node.rng, hist, restrict, k)
        hist = np.vstack([hist, G.encode(spec, g)[None, :]])
    rng2 = tree.node(f"stats/{name}/random").rng
    rand = np.stack([G.encode(spec, G.sample(spec, rng2, restrict)) for _ in range(n)])
    mn, mean = pairwise(spec, hist)
    rmn, rmean = pairwise(spec, rand)
    return {"set": name, "n": n, "maximin_min": round(mn, 3), "maximin_mean": round(mean, 3), "random_min": round(rmn, 3), "random_mean": round(rmean, 3)}


def collect(n: int, seed: int = 1) -> list[dict]:
    rows = []
    for word, gname in OBJECTS:
        gr = GRAMMARS[gname]
        rows.append(run_set(f"object:{word}", gr.spec, gr.restrict(word), n, seed))
    ls = letter_spec()
    fonts = [p.stem for p in legible_fonts("B") if p in legible_fonts("b")]
    rows.append(run_set("letter:B", ls, {"font": fonts}, n, seed))
    rows.append(run_set("stage", STAGE_SPEC, None, n, seed))
    rows.append(run_set("motion", MOTION_SPEC, None, n, seed))
    rows.append(run_set("camera", CAMERA_SPEC, None, n, seed))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    t = time.time()
    rows = collect(a.n)
    print(f"{'set':18s} {'n':>4s}  maximin min / mean    random min / mean")
    for r in rows:
        print(f"{r['set']:18s} {r['n']:4d}  {r['maximin_min']:6.3f} / {r['maximin_mean']:5.3f}     {r['random_min']:6.3f} / {r['random_mean']:5.3f}")
    out = ROOT / ".work" / "variation_stats.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"({time.time() - t:.0f}s) -> {out}")


if __name__ == "__main__":
    main()
