"""Build every lexicon word (N builds each) and report crashes, identity failures after the redraw loop, build time and how often the redraw was needed.

    PYTHONPATH=. python tools/lexicon_check.py [--n 2] [--grammar emoji_extrude] [words...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog.grammars  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.lexicon import load_lexicon  # noqa: E402
from engine.unique import genome as G  # noqa: E402


def main() -> None:
    catalog.grammars.load_all()
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="*")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--grammar", default="")
    a = ap.parse_args()
    tree = SeedTree(21)
    crashes, failed, redraw, ms, total = [], [], 0, [], 0
    for e in load_lexicon().entries:
        if (a.words and e.word not in a.words) or (a.grammar and e.grammar != a.grammar):
            continue
        gr, bw = GRAMMARS[e.grammar], e.build_as or e.word
        rng = tree.node(f"chk/{e.word}").rng
        for i in range(a.n):
            total += 1
            try:
                g = G.sample(gr.spec, rng, gr.restrict(bw))
                t = time.perf_counter()
                b = gr.build(g, bw, tree.node(f"chk/{e.word}/{i}"))
                ms.append(1000 * (time.perf_counter() - t))
            except Exception as ex:  # noqa: BLE001
                crashes.append((e.word, type(ex).__name__, str(ex)[:80]))
                continue
            redraw += b.meta.get("recognition_tries", 1) > 1
            if b.meta.get("recognition"):
                failed.append((e.word, e.grammar, b.meta["recognition"][0]))
    print(f"{total} builds: {len(crashes)} crashes, {len(failed)} identity failures after redraw, {redraw} needed a redraw, mean build {sum(ms) / max(len(ms), 1):.0f} ms, max {max(ms or [0]):.0f} ms")
    for c in crashes[:40]:
        print("  CRASH", c)
    for f in failed[:60]:
        print("  FAIL ", f)


if __name__ == "__main__":
    main()
