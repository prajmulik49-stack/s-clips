"""M3: plan and render ONE letter block live (stage genome, 3D letters + object, caption, wipe to the macro shot), encode it
through ffmpeg (h264_qsv when usable) and report fps and peak RAM. Output goes to .work/ (never out/).

    PYTHONPATH=. python tools/m3_block.py [--letter A --word apple --grammar fruit_round --seed 1 --w 1920 --h 1080 --draft]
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
import catalog.grammars.vehicle  # noqa: E402,F401
from engine.block3d import FPS, Block3D, object_fingerprint_fn, plan_block  # noqa: E402
from engine.compose.render import pick_encoder  # noqa: E402
from engine.render.encode import FrameSink  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402
from engine.unique import genome as G  # noqa: E402


def peak_rss_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)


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
    a = ap.parse_args()
    W, H = a.w, a.h
    t_boot = time.time()
    ga = GL(W, H, a.msaa)
    gb = GL(W, H, a.msaa, ctx=ga.ctx)
    tr = ToyRenderer(ga)
    plan = plan_block(a.seed, a.letter, a.word, a.grammar, None, 116.0, fp_fn=object_fingerprint_fn(ga, tr, a.grammar, a.word),
                      log=print)
    blk = Block3D(tr, plan, ga, gb)
    t_ready = time.time() - t_boot
    codec = a.codec or pick_encoder()
    out = ROOT / ".work" / "m3_block.mp4"
    out.parent.mkdir(exist_ok=True)
    sink = None if a.no_encode else FrameSink(out, W, H, FPS, codec)
    sheet_at = [0, 8, 14, 22, 32, 48, 64, 78, 82, 86, 100, blk.n - 1]
    tiles = []
    t_render = t_write = 0.0
    t0 = time.time()
    for f in range(blk.n):
        t1 = time.perf_counter()
        if f in sheet_at:                                          # sheet frames use the RGBA path (not timed)
            import cv2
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
        wall += time.perf_counter() - t_close                     # include draining the encoder
    import cv2
    cols = 4
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    sp = ROOT / ".work" / "m3_block_sheet.jpg"
    cv2.imwrite(str(sp), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    res = {"letter": a.letter, "word": a.word, "grammar": a.grammar, "seed": a.seed, "resolution": f"{W}x{H}", "msaa": a.msaa,
           "frames": blk.n, "seconds_video": round(blk.n / FPS, 2), "codec": codec, "setup_s": round(t_ready, 1),
           "wall_s": round(wall, 2), "fps_end_to_end": round(blk.n / wall, 1),
           "ms_render_per_frame": round(1000 * t_render / blk.n, 1), "ms_pipe_per_frame": round(1000 * t_write / blk.n, 1),
           "peak_rss_mb": peak_rss_mb(), "gl": ga.info["renderer"], "video": str(out), "sheet": str(sp),
           "stage": G.describe(__import__("engine.render.stage3d", fromlist=["STAGE_SPEC"]).STAGE_SPEC, plan.stage_g)[:140],
           "action": plan.action, "wipe": plan.wipe_kind}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
