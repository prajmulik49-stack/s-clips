"""Segment factories + the parallel frame-range job runner for `make` (spawn workers, 2 by default).

Workers never receive the MusicMap (heavy, not worth pickling): they re-load it from the disk cache
(.cache/<sha>/, ~0.1 s). Every scene is a pure function of its frame, so frame ranges of one segment can be
rendered by different workers and concatenated.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path

from engine.compose.block import BeatClock, BlockScene, StockClip
from engine.compose.factories import make_assets
from engine.compose.render import _worker, concat_segments
from engine.compose.show import ChorusScene, IntroScene, OutroScene
from engine.music.analysis import analyze_music

FPS = 30
_ASSETS: dict = {}


def assets_for(H: int):
    if H not in _ASSETS:
        _ASSETS[H] = make_assets(H, budget_gb=0.6)        # per worker; two workers stay far below 3 GB
    return _ASSETS[H]


class _Wrap:
    def __init__(self, scene, mode: str, f0: int):
        self.scene, self.mode, self.f0 = scene, mode, f0

    def render(self, f: int):
        return self.scene.render(f / FPS if self.mode == "time" else f - self.f0)


@dataclass
class SegFactory:
    kind: str
    payload: object
    music_path: str
    H: int
    f0: int
    n_frames: int
    cast: list
    font: str
    seed: int
    extra: object = None

    def __call__(self):
        mm = analyze_music(self.music_path, use_whisper=False, log=lambda *a: None)
        H = self.H
        W = H * 16 // 9
        if self.kind == "intro":
            return _Wrap(IntroScene(self.payload, mm, self.cast, W, H, self.seed, "sky_blue", self.font), "time", 0)
        if self.kind == "block":
            spec = self.payload
            fpb = float(mm.beatmap.ibi_at((self.f0 + self.n_frames / 2) / FPS)) * FPS
            stock = StockClip(spec.stock_path, W, H) if spec.stock_path else None
            sc = BlockScene(spec, assets_for(H), BeatClock(FPS, fpb), self.n_frames, stock)
            return _Wrap(sc, "local", self.f0)
        if self.kind == "chorus":
            p = self.payload
            return _Wrap(ChorusScene(mm, self.cast, p["glyphs"], p["t0"], p["t1"], W, H, p["seed"], p["bg"],
                                     self.font, p.get("recital")), "time", 0)
        if self.kind == "outro":
            p = self.payload
            return _Wrap(OutroScene(mm, self.cast, p["t0"], W, H, p["seed"], p["line"], p["times"], p["bg"],
                                    self.font), "time", 0)
        raise KeyError(self.kind)


def split_ranges(f0: int, f1: int, max_len: int = 360) -> list[tuple[int, int]]:
    n = f1 - f0
    k = max(1, -(-n // max_len))
    cuts = [f0 + round(i * n / k) for i in range(k + 1)]
    return list(zip(cuts[:-1], cuts[1:], strict=True))


def run_jobs(jobs: list[tuple], workers: int, W: int, H: int, work: Path, codec: str, log=print) -> list[dict]:
    """jobs = [(factory, f0, f1, name)] -> per-job result dicts in the SAME order; segment files in ``work``."""
    work.mkdir(parents=True, exist_ok=True)
    args = [(fac, a, b, str(work / f"{name}.mp4"), W, H, FPS, codec) for fac, a, b, name in jobs]
    total = sum(b - a for _, a, b, _ in jobs)
    done_frames, t0 = 0, time.time()
    results: list[dict] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for r in pool.imap(_worker, args, chunksize=1):
            results.append(r)
            done_frames += r["frames"]
            el = time.time() - t0
            log(f"  rendered {done_frames}/{total} frames  ({done_frames / max(el, 1e-6):.1f} fps, "
                f"ETA {(total - done_frames) / max(done_frames / max(el, 1e-6), 1e-6) / 60:.1f} min)")
    return results


def concat(work: Path, names: list[str], out: Path) -> None:
    concat_segments([work / f"{n}.mp4" for n in names], out)
