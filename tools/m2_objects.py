"""M2 contact sheets: N procedural objects of one word chosen by maximin against everything used before, with the
distance numbers. Nothing is saved except the sheet (.work/) and, with --persist, the genomes (registry.sqlite).

    PYTHONPATH=. python tools/m2_objects.py --word apple --grammar fruit_round --n 40
    PYTHONPATH=. python tools/m2_objects.py --all        # apple / cat / bus
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog.grammars.animal_toy  # noqa: E402,F401
import catalog.grammars.fruit_round  # noqa: E402,F401
import catalog.grammars.vehicle  # noqa: E402,F401
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.letters3d import Placed, Stage, release_parts, stage_scene  # noqa: E402
from engine.render.objects3d import fingerprint_image, object_parts  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from engine.unique.fingerprint import dhash64, hamming  # noqa: E402
from engine.unique.store import GenomeStore, choose  # noqa: E402

STAGE = Stage(eye=(0.0, 0.75, 2.45), target=(0.0, 0.5, 0.0), fov=34.0)


def pairwise_stats(spec: G.Spec, genomes: list[dict]) -> tuple[float, float]:
    vs = np.stack([G.encode(spec, g) for g in genomes])
    allp = np.concatenate([G.distances(spec, vs[i], vs[i + 1:]) for i in range(len(vs) - 1)])
    return float(allp.min()), float(allp.mean())


def run(word: str, grammar: str, n: int, k: int, seed: int, persist: bool, w: int = 800, h: int = 450) -> dict:
    import cv2
    gr = GRAMMARS[grammar]
    rng = np.random.Generator(np.random.PCG64(seed))
    store = GenomeStore() if persist else None
    gl = GL(w, h, 4)
    tr = ToyRenderer(gl)
    hist = store.history("object", word, grammar, gr.spec) if store else np.zeros((0, gr.spec.dim))
    used: list[dict] = []
    tiles, hashes, build_ms = [], [], []
    restrict = gr.restrict(word)
    for i in range(n):
        t0 = time.time()
        g, dmin = choose(gr.spec, rng, hist, restrict, k)
        built = gr.build(g, word)
        build_ms.append(1000 * (time.time() - t0))
        parts = object_parts(tr, built)
        yaw = float(rng.uniform(-38, 38))
        gl.begin((*STAGE.bot, 1.0))
        stage_scene(tr, STAGE, [Placed(parts, (0, 0, 0), yaw=yaw, scale_=1.0)])
        gl.end()
        im = gl.read(3)
        tile = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
        hh = dhash64(fingerprint_image(gl, tr, parts))
        release_parts(parts)
        near = min((hamming(hh, x) for x in hashes), default=64)
        hashes.append(hh)
        hist = np.vstack([hist, G.encode(gr.spec, g)[None, :]])
        used.append(g)
        label = f"#{i + 1} d={dmin:.2f} h={near}"
        cv2.putText(tile, label, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(tile[..., ::-1].copy())
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = ROOT / ".work" / f"m2_{word}_{n}.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    pmin, pmean = pairwise_stats(gr.spec, used)
    ham = [min(hamming(hashes[i], hashes[j]) for j in range(i)) for i in range(1, len(hashes))]
    # baseline: the same count drawn WITHOUT maximin (K=1)
    rng2 = np.random.Generator(np.random.PCG64(seed + 99))
    base = [G.sample(gr.spec, rng2, restrict) for _ in range(n)]
    bmin, bmean = pairwise_stats(gr.spec, base)
    return {"word": word, "n": n, "k": k, "sheet": str(out), "pair_min": round(pmin, 3), "pair_mean": round(pmean, 3),
            "baseline_pair_min_k1": round(bmin, 3), "baseline_pair_mean_k1": round(bmean, 3),
            "dhash_nearest_min": int(min(ham)), "dhash_nearest_mean": round(float(np.mean(ham)), 1),
            "dhash_lt10": int(sum(x < 10 for x in ham)), "build_ms_mean": round(float(np.mean(build_ms)), 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--word", default="apple")
    ap.add_argument("--grammar", default="fruit_round")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--persist", action="store_true")
    a = ap.parse_args()
    jobs = [("apple", "fruit_round"), ("cat", "animal_toy"), ("bus", "vehicle")] if a.all else [(a.word, a.grammar)]
    for word, gname in jobs:
        print(run(word, gname, a.n, a.k, a.seed, a.persist), flush=True)


if __name__ == "__main__":
    main()
