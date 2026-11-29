"""Recognisability pass rates: for each word, N maximin-free random builds (restrict-respecting) -> share that pass every identity
rule on the FIRST try (no redraw), and the most common failure.

    PYTHONPATH=. python tools/recognise_rate.py [--n 60] [words...]
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog.grammars  # noqa: E402
from engine.core.params import build_context  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.geom.recognise import check  # noqa: E402
from engine.lexicon import load_lexicon  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from tools.identity_survey import SONG  # noqa: E402


def rate(word: str, n: int, seed: int = 7) -> tuple[float, collections.Counter]:
    lex = load_lexicon()
    ent = lex.match(word)[0]
    gr = GRAMMARS[ent.grammar]
    tree = SeedTree(seed)
    rng = tree.node(f"rate/{word}").rng
    fails: collections.Counter = collections.Counter()
    ok = 0
    for i in range(n):
        g = G.sample(gr.spec, rng, gr.restrict(ent.word))
        from engine.creative.eyes import draw_eye_style
        with build_context(tree.node(f"rate/{word}/{i}")):
            built = gr._build(g, ent.word)                     # raw micro build, no redraw loop
            built.eye_style = draw_eye_style("eyes")
        bad = check(built, ent.word)
        if not bad:
            ok += 1
        for b in bad:
            fails[b.split(" not in")[0].split("=")[0] if "not in" in b else b] += 1
    return ok / n, fails


def main() -> None:
    catalog.grammars.load_all()
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="*")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    for w in a.words or SONG:
        r, f = rate(w, a.n)
        print(f"{w:12s} first-try pass {r * 100:5.1f}%   " + "; ".join(f"{k} x{v}" for k, v in f.most_common(3)))


if __name__ == "__main__":
    main()
