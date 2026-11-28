"""M1 contact sheet: N procedural 3D letters (default 'B', 24) - each a fresh letter genome (font x depth x bevel x material x colours
x operator recipe, chosen by maximin) plus micro draws, googly eyes with their own style genome, and a freshly sampled stage.
Everything is generated live (only the font files are loaded). Output: .work/ (never out/).

    PYTHONPATH=. python tools/m1_letters.py [--char B] [--n 24] [--seed 1]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.core.params import build_context  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.core.variation import ParamLog  # noqa: E402
from engine.creative.letters import build_letter_body, letter_spec  # noqa: E402
from engine.creative.stage import STAGE_SPEC, make_stage  # noqa: E402
from engine.geom.legibility import legible_fonts  # noqa: E402
from engine.render.eyes3d import eye_parts  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.letters3d import Placed, stage_scene  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from engine.unique.store import choose  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="B")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    a = ap.parse_args()
    import cv2
    tree = SeedTree(a.seed)
    log = ParamLog()
    gl = GL(a.w, a.h, 4)
    tr = ToyRenderer(gl)
    spec = letter_spec()
    fonts = [p.stem for p in legible_fonts(a.char.upper()) if p in legible_fonts(a.char.lower())]
    hist = np.zeros((0, spec.dim))
    node = tree.node(f"m1/{a.char}")
    tiles, recipes = [], 0
    t0 = time.time()
    for i in range(a.n):
        g, dmin = choose(spec, node.rng, hist, {"font": fonts}, 8)
        hist = np.vstack([hist, G.encode(spec, g)[None, :]])
        with build_context(tree.node(f"m1/{a.char}/{i}/body"), log):
            body = build_letter_body(tr, g, a.char)
        sg = G.sample(STAGE_SPEC, tree.node(f"m1/{a.char}/{i}/stage").rng)
        with build_context(tree.node(f"m1/{a.char}/{i}/stagebuild"), log):
            stage, _ = make_stage(sg)
        stage.eye, stage.target, stage.fov = (0.0, 0.8, 3.4), (0.0, 0.5, 0.0), 34.0
        recipes += bool(body.recipe)
        parts = [body.part, *eye_parts(tr, (body.eye_xy[0], body.eye_xy[1], body.eye_z), body.eye_radius,
                                       body.eye_radius * 2 * body.eye_style.gap_mul, body.eye_style)]
        gl.begin((*stage.bot, 1.0))
        stage_scene(tr, stage, [Placed(parts, (0.0, 0.0, 0.0), yaw=float(node.rng.uniform(-28, 28)))])
        gl.end()
        im = gl.read(3)
        body.part.gpu.release()                        # eyes share the renderer's unit sphere: release only the letter
        tile = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
        ops = "+".join(op for op, _ in body.recipe) or "-"
        cv2.putText(tile, f"{g['font']} d{g['depth']:.2f} {g['pattern']} [{ops}]", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(tile[..., ::-1].copy())
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = ROOT / ".work" / f"m1_{a.char}_variants.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    from tools.variation_stats import pairwise
    pmin, pmean = pairwise(spec, hist)
    print(f"{a.n} letters in {time.time() - t0:.1f}s, fonts={len(fonts)}, with operator recipe={recipes}/{a.n}, "
          f"pair dist min={pmin:.3f} mean={pmean:.3f}, params logged={len(log)} -> {out}")


if __name__ == "__main__":
    main()
