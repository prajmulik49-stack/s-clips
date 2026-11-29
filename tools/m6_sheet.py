"""M6 sheets: N builds of each requested word (maximin genomes + micro seeds) on one contact sheet, plus the recognisability verdicts.

    PYTHONPATH=. python tools/m6_sheet.py eagle parrot butterfly [--n 8] [--seed 1] [--out name]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

import engine.creative.show  # noqa: E402,F401  (registers every grammar)
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.core.variation import ParamLog  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.lexicon import load_lexicon  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.letters3d import Placed, release_parts, stage_scene  # noqa: E402
from engine.render.objects3d import object_parts  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from engine.unique.store import choose  # noqa: E402
from tools.m2_objects import stage_for_tiles  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="+")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="m6")
    a = ap.parse_args()
    lex = load_lexicon()
    tree, log = SeedTree(a.seed), ParamLog()
    gl = GL(640, 360, 4)
    tr = ToyRenderer(gl)
    stage = stage_for_tiles(a.seed)
    rows = []
    for w in a.words:
        ent = lex.by_word[w.replace("-", "")] if w.replace("-", "") in lex.by_word else lex.match(w)[0]
        gr = GRAMMARS[ent.grammar]
        hist = np.zeros((0, gr.spec.dim))
        node = tree.node(f"m6/{w}")
        tiles = []
        for i in range(a.n):
            g, _d = choose(gr.spec, node.rng, hist, gr.restrict(ent.word), 8)
            hist = np.vstack([hist, G.encode(gr.spec, g)[None, :]])
            b = gr.build(g, ent.word, tree.node(f"m6/{w}/{i}"), log)
            parts = object_parts(tr, b)
            gl.begin((*stage.bot, 1.0))
            stage_scene(tr, stage, [Placed(parts, (0, 0, 0), yaw=float(node.rng.uniform(-35, 35)))])
            gl.end()
            t = cv2.resize(gl.read(3), (400, 225), interpolation=cv2.INTER_AREA)
            bad = gr.verify(b) + list(b.meta.get("recognition", []))
            cv2.putText(t, f"{w} #{i + 1}" + (" FAIL " + bad[0][:28] if bad else ""), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 0, 0) if bad else (30, 30, 30), 1, cv2.LINE_AA)
            tiles.append(t[..., ::-1].copy())
            release_parts(parts)
        rows.append(np.hstack(tiles))
    out = ROOT / ".work" / f"{a.out}.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out)


if __name__ == "__main__":
    main()
