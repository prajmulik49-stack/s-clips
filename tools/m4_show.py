"""M4 demo: render the first N seconds of the real song as the full show (intro dance, lyric-driven blocks) with the song's audio.
Output: .work/m4_show.mp4 + sheet + report (never out/).

    PYTHONPATH=. python tools/m4_show.py [--seed 1] [--blocks 4] [--w 1920 --h 1080]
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

import cv2  # noqa: E402

from engine.core.consts import FPS  # noqa: E402
from engine.creative.show import Show  # noqa: E402
from engine.footage.pool import Pool  # noqa: E402
from engine.music.analysis import analyze_music  # noqa: E402
from engine.render.encode import FrameSink  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.toy import ToyRenderer  # noqa: E402
from tools.m3_block import peak_rss_mb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--msaa", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pool", action="store_true", help="use the footage pool + repeat ladder (and record the usage)")
    ap.add_argument("--commit", action="store_true", help="with --pool: write the usage to registry.sqlite")
    a = ap.parse_args()
    music = sorted((ROOT / "music").glob("*.mp3"))[0]
    mm = analyze_music(music)
    pool = Pool() if a.pool else None
    show = Show(mm, a.seed, pool=pool, video_id=f"m4{a.tag}-{a.seed}")
    last = show.slots[min(a.blocks, len(show.slots)) - 1]
    f_to = last.f1
    print("\n".join(show.describe()[: a.blocks + 3]))
    ga = GL(a.w, a.h, a.msaa)
    gb = GL(a.w, a.h, a.msaa, ctx=ga.ctx)
    tr = ToyRenderer(ga)
    out = ROOT / ".work" / f"m4_show{a.tag}.mp4"
    sink = FrameSink(out, a.w, a.h, FPS, None, audio=music, audio_ss=0.0, audio_t=f_to / FPS, comment=f"abc-engine v3 seed={a.seed}. {show.credits()}"[:3000])
    marks = {}
    t0 = time.time()
    n = 0
    for f, buf in show.frames(tr, ga, gb, 0, f_to):
        sink.write(buf)
        n += 1
        if f % 45 == 0:
            marks[f] = None
    sink.close()
    if a.commit:
        show.commit()
    wall = time.time() - t0
    # contact sheet from the encoded video
    cap = cv2.VideoCapture(str(out))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for f in np.linspace(0, total - 1, 16).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if ok:
            tiles.append(cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)])
    sp = ROOT / ".work" / f"m4_show_sheet{a.tag}.jpg"
    cv2.imwrite(str(sp), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    vr = ROOT / ".work" / f"variation_report_m4{a.tag}.json"
    show.log.save(vr)
    print(json.dumps({"frames": n, "seconds": round(n / FPS, 1), "wall_s": round(wall, 1), "fps_end_to_end": round(n / wall, 1), "peak_rss_mb": peak_rss_mb(),
                      "sampled_creative_params": len(show.log), "video": str(out), "sheet": str(sp), "report": str(vr)}, indent=1))


if __name__ == "__main__":
    main()
