"""CLIP spot check of generated objects (offline; approved use): N builds per song word are rendered alone on a plain stage and a CLIP zero-shot
classifier is asked which word it shows - among the 26 song words and among the whole lexicon. A third number removes our googly eyes.

    PYTHONPATH=. python tools/clip_spotcheck.py [--n 6] [--prompt photo|toy]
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
from engine.footage import clipcheck  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.lexicon import load_lexicon  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.letters3d import Placed, release_parts, stage_scene  # noqa: E402
from engine.render.objects3d import object_parts  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from tools.identity_survey import SONG  # noqa: E402
from tools.m2_objects import stage_for_tiles  # noqa: E402


def render_set(n: int, eyes: bool = True, seed: int = 4) -> dict[str, list[np.ndarray]]:
    catalog.grammars.load_all()
    lex, tree = load_lexicon(), SeedTree(seed)
    gl = GL(448, 448, 4)
    tr = ToyRenderer(gl)
    st = stage_for_tiles(3)
    st.eye, st.target = (0.0, 0.75, 2.4), (0.0, 0.5, 0.0)
    out: dict[str, list[np.ndarray]] = {}
    for w in SONG:
        ent = lex.match(w)[0]
        gr = GRAMMARS[ent.grammar]
        rng = tree.node(f"clip/{w}").rng
        out[w] = []
        for i in range(n):
            g = G.sample(gr.spec, rng, gr.restrict(ent.word))
            b = gr.build(g, ent.word, tree.node(f"clip/{w}/{i}"))
            parts = object_parts(tr, b, eyes=eyes)
            gl.begin((*st.bot, 1.0))
            stage_scene(tr, st, [Placed(parts, (0, 0, 0), yaw=float(rng.uniform(-25, 25)))])
            gl.end()
            out[w].append(gl.read(3).copy())
            release_parts(parts)
    return out


def score(sets: dict[str, list[np.ndarray]], prompt: str) -> dict:
    lex_words = [e.word for e in load_lexicon().entries]
    res = {"song26": {}, "lexicon": {}}
    for w, ims in sets.items():
        for key, words in (("song26", SONG), ("lexicon", list(dict.fromkeys([*SONG, *lex_words])))):
            pr = clipcheck.probabilities(ims, words, prompt)
            idx = words.index(w)
            rank = (pr > pr[:, [idx]]).sum(1)
            res[key][w] = {"top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()), "p": float(pr[:, idx].mean())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--prompt", default="photo", choices=["photo", "toy"])
    a = ap.parse_args()
    sets = render_set(a.n)
    res = score(sets, a.prompt)
    print(f"prompt '{clipcheck.PROMPTS[a.prompt]}', {a.n} builds per word")
    for key in ("song26", "lexicon"):
        r = res[key]
        print(f"{key}: top-1 {np.mean([v['top1'] for v in r.values()]) * 100:.0f}%  top-5 {np.mean([v['top5'] for v in r.values()]) * 100:.0f}%  (chance top-1 {100 / (26 if key == 'song26' else len(load_lexicon().entries)):.1f}%)")
    print("per word (song26 top-1 / lexicon top-5): " + "  ".join(f"{w} {res['song26'][w]['top1'] * 100:.0f}/{res['lexicon'][w]['top5'] * 100:.0f}" for w in SONG))
    out = ROOT / ".work" / f"clip_spotcheck_{a.prompt}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
