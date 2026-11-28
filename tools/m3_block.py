"""M3: plan and render ONE letter block live from a video seed (seed tree -> director -> renderer), encode it through ffmpeg and
report fps and peak RAM. Also writes variation_report.json. Output goes to .work/ (never out/).

    PYTHONPATH=. python tools/m3_block.py [--letter A --word apple --grammar fruit_round --seed 1 --w 1920 --h 1080]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import catalog.grammars.animal_toy  # noqa: E402,F401
import catalog.grammars.fruit_round  # noqa: E402,F401
import catalog.grammars.object_lathe  # noqa: E402,F401
import catalog.grammars.vehicle  # noqa: E402,F401
from engine.compose.render import pick_encoder  # noqa: E402
from engine.core.consts import FPS  # noqa: E402
from engine.core.seedtree import SeedTree  # noqa: E402
from engine.core.variation import ParamLog  # noqa: E402
from engine.creative.block import Block3D  # noqa: E402
from engine.creative.director import plan_block, plan_stage  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.render.encode import FrameSink  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.objects3d import fingerprint_object  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402


def peak_rss_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)


def make_block(seed: int, letter: str, word: str, grammar: str, W: int, H: int, msaa: int, k: int = 0, log: ParamLog | None = None):
    tree = SeedTree(seed)
    log = log if log is not None else ParamLog()
    ga = GL(W, H, msaa)
    gb = GL(W, H, msaa, ctx=ga.ctx)
    tr = ToyRenderer(ga)
    stage_g = plan_stage(tree, None, log)

    def fp(genome):
        return fingerprint_object(ga, tr, GRAMMARS[grammar], genome, word)

    plan = plan_block(tree, k, letter, word, grammar, stage_g, None, log, 116.0, fp_fn=fp)
    blk = Block3D(tr, plan, tree, log, ga, gb)
    return blk, plan, log, ga


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--letter", default="A")
    ap.add_argument("--word", default="apple")
    ap.add_argument("--grammar", default="fruit_round")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--msaa", type=int, default=4)
    ap.add_argument("--codec", default="")
    ap.add_argument("--no-encode", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t_boot = time.time()
    blk, plan, log, ga = make_block(a.seed, a.letter, a.word, a.grammar, a.w, a.h, a.msaa)
    t_ready = time.time() - t_boot
    codec = a.codec or pick_encoder()
    out = ROOT / ".work" / f"m3_block{a.tag}.mp4"
    out.parent.mkdir(exist_ok=True)
    sink = None if a.no_encode else FrameSink(out, a.w, a.h, FPS, codec)
    marks = sorted({0, blk.f_hit["up"] // 2, blk.f_hit["up"], blk.f_hit["lo"], blk.f_hit["obj"], blk.f_hit["cap"] + 4, blk.f_wipe - 4, blk.f_wipe + 2,
                    blk.f_wipe + blk.wipe_len // 2, blk.f_wipe + blk.wipe_len + 2, blk.f_wipe + blk.wipe_len + 20, blk.n - 1})
    tiles = []
    t_render = t_write = 0.0
    t0 = time.time()
    import cv2
    for f in range(blk.n):
        t1 = time.perf_counter()
        if f in marks:
            tiles.append(cv2.resize(np.ascontiguousarray(blk.render(f)[::-1, :, :3]), (480, 270), interpolation=cv2.INTER_AREA))
            t1 = time.perf_counter()
        buf = blk.render_nv12(f)
        t2 = time.perf_counter()
        t_render += t2 - t1
        if sink is not None:
            sink.write(buf)
            t_write += time.perf_counter() - t2
    wall = time.time() - t0
    if sink is not None:
        t_close = time.perf_counter()
        sink.close()
        wall += time.perf_counter() - t_close
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    sp = ROOT / ".work" / f"m3_block_sheet{a.tag}.jpg"
    cv2.imwrite(str(sp), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    vr = ROOT / ".work" / f"variation_report{a.tag}.json"
    log.save(vr)
    res = {"letter": a.letter, "word": a.word, "grammar": a.grammar, "seed": a.seed, "resolution": f"{a.w}x{a.h}", "msaa": a.msaa,
           "frames": blk.n, "codec": codec, "setup_s": round(t_ready, 1), "wall_s": round(wall, 2), "fps_end_to_end": round(blk.n / wall, 1),
           "ms_render_per_frame": round(1000 * t_render / blk.n, 1), "ms_pipe_per_frame": round(1000 * t_write / blk.n, 1),
           "peak_rss_mb": peak_rss_mb(), "gl": ga.info["renderer"], "sampled_creative_params": len(log), "variation": log.summary(),
           "video": str(out), "sheet": str(sp), "variation_report": str(vr), "action": plan.action.kind, "wipe": plan.layout.wipe_kind}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
