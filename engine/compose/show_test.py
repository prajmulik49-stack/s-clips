"""Render test: one sheet per intro variant (+ a hero frame each) into .work/ — never out/."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from engine.compose.cast import generate_cast
from engine.compose.show import FPS, IntroScene, plan_intro
from engine.config import ROOT, make_rng
from engine.music.analysis import analyze_music

WORK = ROOT / ".work"


def intro_sheets(seed: int = 7, H: int = 540, cast_mode: str = "mixed", log=print) -> dict:
    W = H * 16 // 9
    mm = analyze_music(sorted((ROOT / "music").glob("*.mp3"))[0], log=log)
    cast = generate_cast(make_rng(seed), 5, cast_mode)
    out_dir = WORK / "intro_variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"cast": [(k.proportion, k.hair_style, k.accessory) for k in cast], "variants": {}}
    for variant in ("run_in", "spotlight", "parade", "circle"):
        plan = plan_intro(make_rng(seed), mm, variant=variant, log=log)
        sc = IntroScene(plan, mm, cast, W, H, seed)
        bm = mm.beatmap
        bp0 = float(bm.beat_pos(plan.t0))
        marks = {"pre-roll": max(plan.t0 - 1.0, 0.2), "enter b1.5": float(bm.time_of_beat(bp0 + 1.5)),
                 "enter b3": float(bm.time_of_beat(bp0 + 3.0)), "letters b5.5": float(bm.time_of_beat(bp0 + 5.5)),
                 "title +.6": plan.title_t + 0.6 * bm.ibi_at(plan.title_t),
                 "freeze +.3": plan.freeze_t + 0.3 * bm.ibi_at(plan.freeze_t),
                 "whip": plan.whip_t0 + 3 / FPS, "A lands": plan.T1}
        tiles, ms = [], []
        t_all = time.time()
        for name, t in marks.items():
            # settle eye physics deterministically: render the 8 frames before the mark (as in a real run)
            f0 = int(round(t * FPS))
            for g in range(max(f0 - 6, 0), f0):
                sc.render(g / FPS)
            t0 = time.time()
            im = sc.render(f0 / FPS)
            ms.append(1000 * (time.time() - t0))
            tile = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
            cv2.putText(tile, f"{name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 2, cv2.LINE_AA)
            tiles.append(tile)
            if name == "title +.6":
                cv2.imwrite(str(out_dir / f"{variant}_hero.png"), im)
        rows = [np.hstack(tiles[:4]), np.hstack(tiles[4:])]
        sheet = out_dir / f"intro_{variant}.jpg"
        cv2.imwrite(str(sheet), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        res["variants"][variant] = {"sheet": str(sheet), "bars": plan.bars, "t0": round(plan.t0, 2),
                                    "T1": round(plan.T1, 2), "line": plan.line.text, "line_src": plan.line.source,
                                    "ms_per_frame": round(float(np.mean(ms))), "wall_s": round(time.time() - t_all, 1),
                                    "beat_events_ok": all(bm.on_beat_frame_error(t) < 1.0
                                                          for _, t in sc.beat_events())}
        log(f"{variant}: {res['variants'][variant]}")
    return res


__all__ = ["intro_sheets", "Path"]
