"""Render test: N seconds of K kids dancing to a real stretch of a song → contact sheet in .work/ (never out/)."""
from __future__ import annotations

import glob
import time
from pathlib import Path

import cv2
import numpy as np

from engine.assets.kids import pack_all
from engine.compose.cast import generate_cast
from engine.compose.danceset import make_stage
from engine.compose.sprites import EyeBank
from engine.compose.stage import Background, Camera
from engine.config import ROOT, make_rng
from engine.music.analysis import analyze_music

WORK = ROOT / ".work"


def dance_sheet(seconds: float = 3.0, n_kids: int = 4, seed: int = 7, start: float | None = None, H: int = 540,
                sheet_fps: int = 10, out: Path | None = None, cast_mode: str = "mixed", log=print) -> dict:
    fps = 30
    W = H * 16 // 9
    pack_all()
    music_files = sorted((ROOT / "music").glob("*.mp3"))
    mm = analyze_music(music_files[0] if music_files else None, use_whisper=True, log=log)
    bm = mm.beatmap
    # pick a lively stretch: the highest-energy 3 s window that starts on a downbeat
    if start is None:
        bars = bm.bar_starts
        best, start = -1.0, float(bars[0])
        for b in bars[:-3]:
            e = float(np.mean(mm.energy_at(np.linspace(b, b + seconds, 12))))
            if e > best and b > 20:
                best, start = e, float(b)
    cast = generate_cast(make_rng(seed), n_kids, cast_mode)
    bg = Background.from_file(str(ROOT / "assets/backgrounds/sky_blue.png"), W, H)
    eyes = EyeBank()
    stage = make_stage(cast, seed, mm, start - 8 * bm.bar_seconds_at(start), start + seconds + 4, W, H, eyes,
                       n_frames=10**5, formation_every_bars=1)
    cam = Camera(W, H)
    n = int(seconds * fps)
    tiles, t_render = [], []
    for f in range(0, n):
        t = start + f / fps
        t0 = time.time()
        canvas = bg.frame(cam)
        cv2.line(canvas, (0, int(0.84 * H)), (W, int(0.84 * H)), (232, 238, 248), 1)
        stage.draw(canvas, t)
        t_render.append(time.time() - t0)
        if f % (fps // sheet_fps) == 0:
            tiles.append(cv2.resize(canvas, (320, 180), interpolation=cv2.INTER_AREA)[..., ::-1])
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros((180, 320, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    out = out or WORK / "dance_test" / "dance_3s.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    ph = stage.phrases
    return {"sheet": str(out), "start": start, "frames": n, "ms_per_frame": 1000 * float(np.mean(t_render)),
            "cast": [(k.proportion, k.hair_style, k.accessory) for k in cast],
            "moves": [p.moves for p in ph if p.t0 <= start + seconds and p.t1 >= start][:3],
            "formations": [p.formation for p in ph if p.t0 <= start + seconds and p.t1 >= start]}


__all__ = ["dance_sheet", "glob"]
