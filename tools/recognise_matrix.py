"""Cross-word acceptance matrix: builds of word A (rows) judged by the identity rules of word B (columns). A good rule set accepts its
own word (diagonal ~100 %) and rejects the others (off-diagonal ~0 %). Writes .work/recognise_matrix.json.

    PYTHONPATH=. python tools/recognise_matrix.py [--n 12]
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
from engine.core.params import build_context  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.creative.eyes import draw_eye_style  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.geom.recognise import analyse, check_analysed  # noqa: E402
from engine.lexicon import load_lexicon  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from tools.identity_survey import SONG  # noqa: E402


def matrix(n: int, seed: int = 11) -> np.ndarray:
    lex, tree = load_lexicon(), SeedTree(seed)
    m = np.zeros((len(SONG), len(SONG)))
    for i, w in enumerate(SONG):
        ent = lex.match(w)[0]
        gr = GRAMMARS[ent.grammar]
        rng = tree.node(f"mx/{w}").rng
        for k in range(n):
            g = G.sample(gr.spec, rng, gr.restrict(ent.word))
            with build_context(tree.node(f"mx/{w}/{k}")):
                b = gr._build(g, ent.word)
                b.eye_style = draw_eye_style("eyes")
            an = analyse(b)
            for j, w2 in enumerate(SONG):
                m[i, j] += not check_analysed(an, w2)
    return m / n


def main() -> None:
    catalog.grammars.load_all()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    m = matrix(a.n)
    diag = np.diag(m)
    off = m - np.diag(diag)
    print(f"own-word acceptance: min {diag.min():.2f} mean {diag.mean():.3f}")
    print(f"other-word acceptance: max {off.max():.2f} mean {off.sum() / (len(SONG) * (len(SONG) - 1)):.4f}")
    for i, w in enumerate(SONG):
        if diag[i] < 0.9:
            print(f"  LOW own acceptance: {w} {diag[i]:.2f}")
        acc = [(SONG[j], m[i, j]) for j in range(len(SONG)) if j != i and m[i, j] > 0]
        if acc:
            print(f"  {w} builds are also accepted as: " + ", ".join(f"{x} {v:.2f}" for x, v in acc))
    out = ROOT / ".work" / "recognise_matrix.json"
    out.write_text(json.dumps({"words": SONG, "matrix": m.round(3).tolist()}), encoding="utf-8")


if __name__ == "__main__":
    main()
