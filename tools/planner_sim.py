"""Planner simulation (spec section 6): plan N videos of the real song WITHOUT rendering. Each video draws every block's genomes against the
registry history of the earlier videos, chooses footage with the repeat ladder, and commits both. Reports planner time per video, the
ladder rungs over time, and the closest pair of object genomes per word. Works in a temp registry (your registry.sqlite is not touched).

    PYTHONPATH=. python tools/planner_sim.py [--videos 300] [--ladder-only 5000]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.core.variation import ParamLog  # noqa: E402
from engine.creative.show import Show  # noqa: E402
from engine.footage.ladder import LadderState, choose_state  # noqa: E402
from engine.footage.pool import Pool, Window  # noqa: E402
from engine.geom.grammar import GRAMMARS  # noqa: E402
from engine.music.analysis import analyze_music  # noqa: E402
from engine.unique import genome as G  # noqa: E402
from engine.unique.store import GenomeStore  # noqa: E402


def ladder_only(n_videos: int, pool: Pool) -> None:
    words = pool.words()
    wins = {w: pool.windows(w) for w in words}
    state = {w: LadderState() for w in words}
    rng = np.random.default_rng(1)
    counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    t = time.time()
    first_rung4 = None
    for v in range(n_videos):
        for w in words:
            for _ in range(2):                                   # the song sings every word twice; a choice counts as used at once
                c = choose_state(wins[w], state[w], rng)
                counts[c.rung] += 1
                if c.rung == 4 and first_rung4 is None:
                    first_rung4 = v
                if c.triple:
                    state[w].add(c.triple)
    print(f"ladder-only: {n_videos} videos x {len(words)} words x 2 passes in {time.time() - t:.1f}s ({(time.time() - t) / n_videos * 1000:.2f} ms/video); "
          f"rung counts {counts}; first rung-4 use at video {first_rung4}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=100)
    ap.add_argument("--ladder-only", type=int, default=0)
    ap.add_argument("--no-render", action="store_true", help="accepted for clarity: the simulation never renders (no GL context is created)")
    ap.add_argument("--log-every", type=int, default=100, help="progress line every N videos")
    a = ap.parse_args()
    music = sorted((ROOT / "music").glob("WhatsApp*.mp3"))[0]
    mm = analyze_music(music)
    real = Pool()
    if a.ladder_only:
        ladder_only(a.ladder_only, real)
    if not a.videos:
        return
    tmp = Path(tempfile.mkdtemp()) / "sim.sqlite"
    store = GenomeStore(tmp)
    store.con.execute("PRAGMA synchronous=OFF")
    pool = Pool(store)
    for w in real.words():
        for x in real.windows(w):
            pool.add(Window(x.word_id, x.clip_id, x.path, x.start, x.length, x.license, x.author, x.page_url, x.offset))
    times, rungs, cpu = [], [], []
    for v in range(a.videos):
        t = time.perf_counter()
        c0 = time.process_time()
        show = Show(mm, 1000 + v, log=ParamLog(), store=store, pool=pool, video_id=f"sim{v}")
        plans = show.plan_all()
        show.commit_genomes(plans)
        show.commit()
        times.append(time.perf_counter() - t)
        cpu.append(time.process_time() - c0)
        rungs.append([c.rung for c in show.footage.values()])
        if (v + 1) % a.log_every == 0:
            print(f"  .. {v + 1} videos, last {np.mean(times[-a.log_every:]):.2f}s/video (cpu {np.mean(cpu[-a.log_every:]):.2f}s)", flush=True)
    r = np.array(rungs)
    print(f"planner: {a.videos} videos, {np.mean(times):.2f}s wall mean / {np.max(times):.2f}s max / cpu {np.mean(cpu):.2f}s mean per video (limit 2 s); first 100: {np.mean(times[:100]):.2f}s, last 100: {np.mean(times[-100:]):.2f}s")
    allr = np.array(rungs)
    print("  total rung counts over the run: " + ", ".join(f"{k}={int((allr == k).sum())}" for k in range(1, 6)) + f"  ({allr.shape[1]} blocks per video)")
    for lo in range(0, a.videos, max(a.videos // 5, 1)):
        seg = r[lo:lo + max(a.videos // 5, 1)]
        print(f"  videos {lo:5d}-{lo + len(seg) - 1:5d}: rung shares " + " ".join(f"{k}:{(seg == k).mean() * 100:4.0f}%" for k in range(1, 6)))
    for word, gname in (("apple", "fruit_round"), ("bus", "vehicle"), ("eagle", "winged"), ("octopus", "tentacle")):
        gr = GRAMMARS[gname]
        h = store.history("object", word, gname, gr.spec)
        if len(h) > 1:
            d = min(float(G.distances(gr.spec, h[i], np.delete(h, i, 0)).min()) for i in range(len(h)))
            print(f"  {word}: {len(h)} object genomes used, closest pair distance {d:.3f}")


if __name__ == "__main__":
    main()
