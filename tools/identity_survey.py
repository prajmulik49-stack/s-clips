"""Survey: part inventory and silhouette descriptor percentiles per word over N random builds (helps author catalog/identity.yaml).

    PYTHONPATH=. python tools/identity_survey.py [--n 30] [words...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog.grammars  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.geom.recognise import METRICS, VIEWS, part_stats, view_descriptors  # noqa: E402
from engine.lexicon import load_lexicon  # noqa: E402
from engine.unique import genome as G  # noqa: E402

SONG = ["apple", "butterfly", "car", "dinosaur", "eagle", "frog", "guitar", "horse", "igloo", "jelly", "kangaroo", "lemon", "motorcycle", "nose", "octopus", "parrot", "quilt", "rocket", "snake", "turtle", "unicorn", "volcano", "waterfall", "x-ray", "yak", "zipper"]


def main() -> None:
    catalog.grammars.load_all()
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="*")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    lex = load_lexicon()
    tree = SeedTree(5)
    for w in a.words or SONG:
        ent = lex.match(w)[0]
        gr = GRAMMARS[ent.grammar]
        rng = tree.node(f"survey/{w}").rng
        counts: dict[str, list[int]] = {}
        ds: dict[tuple, list[float]] = {}
        for i in range(a.n):
            g = G.sample(gr.spec, rng, gr.restrict(ent.word))
            b = gr.build(g, ent.word, tree.node(f"survey/{w}/{i}"))
            st = part_stats(b)
            for name in set(counts) | set(st):
                counts.setdefault(name, []).append(st.get(name, {}).get("count", 0))
            d = view_descriptors(b)
            for v in VIEWS:
                for m in METRICS:
                    ds.setdefault((v, m), []).append(d[v][m])
        print(f"== {w} ({ent.grammar})")
        print("  parts:", {k: (min(v), max(v)) for k, v in sorted(counts.items())})
        for v in VIEWS:
            print(f"  {v}: " + "  ".join(f"{m}={np.percentile(ds[(v, m)], 5):.2f}/{np.percentile(ds[(v, m)], 50):.2f}/{np.percentile(ds[(v, m)], 95):.2f}" for m in METRICS))
    _ = json


if __name__ == "__main__":
    main()
