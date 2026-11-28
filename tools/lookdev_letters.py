"""Look-dev harness: render a glyph under several light/material variants into cache/lookdev/ and
build a recoloured comparison sheet (replaces interactive MCP when you want a reproducible run).

    python tools/lookdev_letters.py --font nunito --glyphs AB --variants "base=" "hot=light=0.8,coat=0.6"
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.assets import anchors as A  # noqa: E402
from engine.assets.letters import _job, glyph_dir  # noqa: E402
from engine.assets.pack import load_sprite, pack_view  # noqa: E402
from engine.color import hex_to_linear, linear_to_srgb  # noqa: E402
from engine.config import cfg  # noqa: E402
from engine.models import load_fonts  # noqa: E402

COLORS = ["#e01b1b", "#22d622", "#3030e8"]


def recolor(path: Path, colour: str, bg=(0.93, 0.95, 0.98)) -> np.ndarray:
    D, S, a = load_sprite(path)
    rgb = np.clip(hex_to_linear(colour)[None, None, :] * D[..., None] + S[..., None], 0, 1)
    out = linear_to_srgb(rgb) * a[..., None] + np.array(bg) * (1 - a[..., None])
    return (out * 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", default="nunito")
    ap.add_argument("--glyphs", default="AB")
    ap.add_argument("--views", default="front")
    ap.add_argument("--variants", nargs="+", default=["base="])
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--out", default="cache/lookdev")
    a = ap.parse_args()
    fonts = load_fonts(ROOT / "catalog/fonts.yaml")
    font = fonts.get(a.font)
    ov = A.load_overrides(ROOT / "catalog/eye_anchor_overrides.json")
    rows = []
    for var in a.variants:
        name, _, look = var.partition("=")
        out = ROOT / a.out / name
        jobs = [_job(font, g, a.views.split(","), ov) for g in a.glyphs]
        jf = out / "jobs.json"
        jf.parent.mkdir(parents=True, exist_ok=True)
        jf.write_text(json.dumps({"jobs": jobs}))
        r = subprocess.run([cfg()["paths"]["blender"], "-b", "--factory-startup", "-P",
                            str(ROOT / "blender/render_letters.py"), "--", "--jobs", str(jf),
                            "--out", str(out / "raw"), "--engine", "eevee", "--samples",
                            str(a.samples), "--look", look, "--force"], capture_output=True,
                           text=True)
        for ln in r.stdout.splitlines():
            if ln.startswith("[abc]"):
                print(name, ln)
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-800:])
            return 1
        tiles = []
        for j, g in enumerate(a.glyphs):
            dest = out / f"{g}.png"
            pack_view(out / "raw" / font.id / glyph_dir(g), a.views.split(",")[0], dest)
            D, S, al = load_sprite(dest)
            print(f"  {name} {g}: D p50={np.percentile(D[al > .9], 50):.2f} p95="
                  f"{np.percentile(D[al > .9], 95):.2f} max={D.max():.2f}  S p99.9="
                  f"{np.percentile(S[al > .9], 99.9):.3f} max={S.max():.2f}")
            im = recolor(dest, COLORS[j % 3])
            s = 360 / max(im.shape[:2])
            tiles.append(cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s))))
        h = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 20), (0, 0)), constant_values=240)
                 for t in tiles]
        row = np.hstack(tiles)
        pil = Image.fromarray(row)
        ImageDraw.Draw(pil).text((6, 4), f"{name}: {look}", fill=(0, 0, 0))
        rows.append(np.asarray(pil))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=240) for r in rows]
    sheet = np.vstack(rows)
    cv2.imwrite(str(ROOT / a.out / "sheet.png"), sheet[..., ::-1])
    print("sheet:", ROOT / a.out / "sheet.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
