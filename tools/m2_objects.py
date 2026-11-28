"""M2 contact sheets + micro test: N procedural objects of one word chosen by maximin against everything used before, each built with
its own micro seed; the distance numbers; and the micro test (the SAME genome built 50 times with different micro seeds must give 50
different meshes that all pass the identity checks) with a sheet of 8 micro variants of one genome.

    PYTHONPATH=. python tools/m2_objects.py --all [--n 40]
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
import catalog.grammars.generic_toy  # noqa: E402,F401
import catalog.grammars.object_lathe  # noqa: E402,F401
import catalog.grammars.vehicle  # noqa: E402,F401
from engine.core.hashing import array_hash  # noqa: E402
from engine.core.params import build_context  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.core.variation import ParamLog  # noqa: E402
from engine.creative.stage import STAGE_SPEC, make_stage  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.letters3d import Placed, release_parts, stage_scene  # noqa: E402
from engine.render.objects3d import fingerprint_image, object_parts  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from engine.unique.fingerprint import dhash64, hamming  # noqa: E402
from engine.unique.store import choose  # noqa: E402
from tools.variation_stats import pairwise  # noqa: E402


def stage_for_tiles(seed: int):
    tree = SeedTree(seed)
    g = G.sample(STAGE_SPEC, tree.node("tiles/stage").rng)
    with build_context(tree.node("tiles/stagebuild"), ParamLog()):
        stage, _ = make_stage(g)
    stage.eye, stage.target, stage.fov = (0.0, 0.75, 2.5), (0.0, 0.5, 0.0), 34.0
    return stage


def render_tile(gl, tr, stage, built, yaw: float):
    import cv2
    parts = object_parts(tr, built)
    gl.begin((*stage.bot, 1.0))
    stage_scene(tr, stage, [Placed(parts, (0, 0, 0), yaw=yaw)])
    gl.end()
    tile = cv2.resize(gl.read(3), (480, 270), interpolation=cv2.INTER_AREA)
    h = dhash64(fingerprint_image(gl, tr, parts))
    release_parts(parts)
    return tile, h


def sheet(tiles: list, cols: int, path: Path) -> None:
    import cv2
    tiles = [t[..., ::-1].copy() for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def run(word: str, grammar: str, n: int, seed: int, w: int = 800, h: int = 450) -> dict:
    import cv2
    gr = GRAMMARS[grammar]
    tree = SeedTree(seed)
    log = ParamLog()
    gl = GL(w, h, 4)
    tr = ToyRenderer(gl)
    stage = stage_for_tiles(seed)
    hist = np.zeros((0, gr.spec.dim))
    node = tree.node(f"video/obj/{word}")
    tiles, hashes, build_ms, used = [], [], [], []
    for i in range(n):
        t0 = time.time()
        g, dmin = choose(gr.spec, node.rng, hist, gr.restrict(word), 8)
        built = gr.build(g, word, tree.node(f"video/obj/{word}/{i}"), log)
        build_ms.append(1000 * (time.time() - t0))
        tile, hh = render_tile(gl, tr, stage, built, float(node.rng.uniform(-38, 38)))
        near = min((hamming(hh, x) for x in hashes), default=64)
        hashes.append(hh)
        hist = np.vstack([hist, G.encode(gr.spec, g)[None, :]])
        used.append(g)
        cv2.putText(tile, f"#{i + 1} d={dmin:.2f} h={near}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(tile)
    out = ROOT / ".work" / f"m2_{word}_{n}.jpg"
    out.parent.mkdir(exist_ok=True)
    sheet(tiles, 8, out)
    pmin, pmean = pairwise(gr.spec, hist)
    ham = [min(hamming(hashes[i], hashes[j]) for j in range(i)) for i in range(1, len(hashes))]
    # micro test: ONE genome, 50 micro seeds
    g0 = used[0]
    sigs, bad = set(), 0
    mtiles = []
    for m in range(50):
        b = gr.build(g0, word, tree.node(f"micro/{word}/{m}"), log)
        sigs.add(array_hash(b.merged().pos))
        bad += len(gr.verify(b))
        if m < 8:
            t, _ = render_tile(gl, tr, stage, b, 20.0)
            mtiles.append(t)
    msheet = ROOT / ".work" / f"m2_{word}_micro.jpg"
    sheet(mtiles, 4, msheet)
    return {"word": word, "n": n, "sheet": str(out), "micro_sheet": str(msheet), "pair_min": round(pmin, 3),
            "pair_mean": round(pmean, 3), "dhash_nearest_min": int(min(ham)), "dhash_nearest_mean": round(float(np.mean(ham)), 1),
            "micro_unique_meshes": f"{len(sigs)}/50", "micro_identity_failures": bad, "build_ms_mean": round(float(np.mean(build_ms))),
            "sampled_params_per_object": round(len(log) / (n + 50))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--word", default="apple")
    ap.add_argument("--grammar", default="fruit_round")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    jobs = [("apple", "fruit_round"), ("cat", "animal_toy"), ("bus", "vehicle")] if a.all else [(a.word, a.grammar)]
    for word, gname in jobs:
        print(run(word, gname, a.n, a.seed), flush=True)


if __name__ == "__main__":
    main()
