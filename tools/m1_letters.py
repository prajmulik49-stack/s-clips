"""M1 contact sheet: 24 random 3D letters (default 'B') - font x extrusion x bevel x material x colour x stage, with
googly eyes and a mirror floor, all generated live (nothing loaded but the font files). Output: .work/ (never out/).

    PYTHONPATH=. python tools/m1_letters.py [--char B] [--n 24] [--seed 1]
"""
from __future__ import annotations

import argparse
import colorsys
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.geom.legibility import legible_fonts  # noqa: E402
from engine.render.gl import GL  # noqa: E402
from engine.render.letters3d import LetterLook, Placed, Stage, build_letter_parts, release_parts, stage_scene  # noqa: E402
from engine.render.toy import Lights, ToyRenderer  # noqa: E402


def hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb((h % 1.0), float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1)))


def random_look(rng: np.random.Generator, char: str) -> LetterLook:
    fonts = legible_fonts(char)                      # only fonts whose glyph still reads as the letter (OCR gate)
    font = fonts[int(rng.integers(0, len(fonts)))]
    h = float(rng.random())
    patterns = ["solid", "gradient", "stripes", "dots", "speckle", "rainbow"]
    pat = patterns[int(rng.choice(len(patterns), p=[0.38, 0.2, 0.14, 0.16, 0.06, 0.06]))]
    return LetterLook(
        font=font, char=char, depth=float(rng.uniform(0.16, 0.5)), bevel=float(rng.uniform(0.025, 0.09)),
        tint=hsv(h, rng.uniform(0.7, 0.98), rng.uniform(0.8, 1.0)),
        col2=hsv(h + rng.uniform(0.25, 0.55), rng.uniform(0.6, 0.95), rng.uniform(0.85, 1.0)),
        pattern=pat, pscale=float(rng.uniform(1.6, 4.5)), pphase=float(rng.uniform(-0.3, 0.3)),
        spec=float(rng.uniform(0.25, 0.9)), shin=float(rng.uniform(20, 110)), rim=float(rng.uniform(0.08, 0.4)),
        pupil=(float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.6, 0.5))), eye_scale=float(rng.uniform(0.85, 1.25)))


def random_stage(rng: np.random.Generator) -> Stage:
    hb = float(rng.random())
    kind = ["plain", "plain", "checker", "stripes"][int(rng.integers(0, 4))]
    az = float(rng.uniform(-0.9, 0.9))
    return Stage(
        top=hsv(hb, rng.uniform(0.35, 0.6), 0.95), mid=hsv(hb + 0.03, rng.uniform(0.18, 0.32), 0.98),
        bot=hsv(hb + 0.05, rng.uniform(0.05, 0.14), 1.0), horizon=float(rng.uniform(0.36, 0.5)),
        glow=(float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.6, 0.9))),
        floor=hsv(hb + rng.uniform(-0.05, 0.05), rng.uniform(0.1, 0.3), rng.uniform(0.85, 0.98)),
        floor2=hsv(hb + rng.uniform(-0.05, 0.05), rng.uniform(0.15, 0.4), rng.uniform(0.7, 0.9)), floor_kind=kind,
        floor_scale=float(rng.uniform(0.6, 1.6)), reflectivity=float(rng.uniform(0.35, 0.72)),
        lights=Lights(key_dir=(az, float(rng.uniform(0.7, 1.2)), float(rng.uniform(0.5, 1.0)))),
        eye=(0.0, float(rng.uniform(0.6, 1.0)), 3.4), fov=34.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="B")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    a = ap.parse_args()
    rng = np.random.Generator(np.random.PCG64(a.seed))
    gl = GL(a.w, a.h, 4)
    tr = ToyRenderer(gl)
    import cv2
    tiles = []
    t0 = time.time()
    for i in range(a.n):
        look, stage = random_look(rng, a.char), random_stage(rng)
        parts = build_letter_parts(tr, look)
        item = Placed(parts, (0.0, 0.0, 0.0), yaw=float(rng.uniform(-28, 28)))
        gl.begin((*stage.bot, 1.0))
        stage_scene(tr, stage, [item])
        gl.end()
        im = gl.read(3)
        release_parts(parts)
        tile = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{look.font.stem} d{look.depth:.2f} b{look.bevel:.2f} {look.pattern}", (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(tile[..., ::-1].copy())
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = ROOT / ".work" / f"m1_{a.char}_variants.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{a.n} letters in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
