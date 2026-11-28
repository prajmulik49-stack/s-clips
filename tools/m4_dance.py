"""M4 dance check: render a few frames of the kids dancing to the real song (contact sheet) + fps. Output in .work/.

    PYTHONPATH=. python tools/m4_dance.py [--seed 1] [--t0 0] [--t1 10] [--w 960 --h 540]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from engine.core.consts import FPS  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.core.variation import ParamLog  # noqa: E402
from engine.creative.dance_scene import DanceScene  # noqa: E402
from engine.creative.director import plan_stage  # noqa: E402
from engine.music.analysis import analyze_music  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=10.0)
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    mm = analyze_music(sorted((ROOT / "music").glob("*.mp3"))[0])
    tree, log = SeedTree(a.seed), ParamLog()
    ga = GL(a.w, a.h, 4)
    gb = GL(a.w, a.h, 4, ctx=ga.ctx)
    tr = ToyRenderer(ga)
    sg = plan_stage(tree, None, log)
    t = time.time()
    sc = DanceScene(tr, tree, log, ga, gb, mm, sg, int(a.t0 * FPS), int(a.t1 * FPS), title="A B C")
    print(f"built {sc.n_kids} kids in {time.time() - t:.1f}s; kids: " + ", ".join(f"{k.g['hair']}/{k.g['top']}/{k.g['acc']}" for k in sc.kids))
    idx = np.linspace(0, sc.n - 1, a.n).astype(int)
    tiles = [cv2.resize(np.ascontiguousarray(sc.render(int(f))[::-1, :, :3]), (480, 270), interpolation=cv2.INTER_AREA) for f in idx]
    t = time.time()
    for f in range(0, min(sc.n, 60)):
        sc.render_nv12(f)
    print(f"{60 / (time.time() - t):.1f} fps render+pack at {a.w}x{a.h}")
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    out = ROOT / ".work" / f"m4_dance_{a.seed}.jpg"
    cv2.imwrite(str(out), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out, log.summary())


if __name__ == "__main__":
    main()
