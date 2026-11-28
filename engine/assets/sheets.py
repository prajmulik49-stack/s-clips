"""Debug / review contact sheets for letter assets (CLAUDE_CODE_PROMPT M1.5).

* ``anchor_sheet(font)``   – all 52 glyphs flat, eye pair + red anchor dot, illegible glyphs boxed
* ``rendered_sheet(font)`` – rendered sprites that exist, recoloured, with the anchor from meta.json
* ``recolor_proof(font, glyph)`` – one glyph × 10 palette colours (proves the D/S recolour)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.assets import anchors as A
from engine.assets.letters import ALL_GLYPHS, letters_root, sprite_path
from engine.assets.pack import load_sprite
from engine.color import hex_to_linear, linear_to_srgb
from engine.config import ROOT
from engine.models import load_fonts, load_palettes

BG = (236, 242, 250)


def _label_font(size: int = 13) -> ImageFont.ImageFont:
    p = ROOT / "assets/fonts/nunito.ttf"
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default()


def anchor_sheet(font_id: str, out: Path, cols: int = 13, cell: int = 150) -> Path:
    fonts = load_fonts(ROOT / "catalog/fonts.yaml")
    font = fonts.get(font_id)
    fp = str(ROOT / "assets" / font.file)
    ov = A.load_overrides(ROOT / "catalog/eye_anchor_overrides.json")
    rows = (len(ALL_GLYPHS) + cols - 1) // cols
    im = Image.new("RGB", (cols * cell, rows * cell + 28), BG)
    d = ImageDraw.Draw(im)
    d.text((8, 6), f"{font_id}  —  eye anchors (red dot), eye pair = 0.11·cap, "
                   f"boxed red = illegible", fill=(0, 0, 0), font=_label_font(14))
    lf = _label_font(12)
    for i, g in enumerate(ALL_GLYPHS):
        cx, cy = (i % cols) * cell, (i // cols) * cell + 28
        mask, ppc, x0, base = A.glyph_mask(fp, g, drop_dot=True)
        scale = (cell * 0.55) / ppc
        h, w = mask.shape
        m = cv2.resize(mask.astype(np.uint8) * 255, (max(int(w * scale), 1), max(int(h * scale), 1)),
                       interpolation=cv2.INTER_AREA)
        tile = Image.fromarray(255 - m).convert("L")
        ox = int(cx + cell / 2 - (x0 + (A.geometry(fp, g, True).xmin
                                         + A.geometry(fp, g, True).xmax) / 2 * ppc) * scale)
        by = int(cy + cell * 0.72)
        oy = by - int(base * scale)
        gray = Image.new("RGB", tile.size, (60, 60, 70))
        im.paste(gray, (ox, oy), Image.fromarray(m))
        a = A.compute_anchor(fp, g, font_id, ov)
        ax, ay = ox + (x0 + a.x * ppc) * scale, by - a.y * ppc * scale
        r = A.EYE_D * ppc * scale / 2
        for k in (-1, 1):
            ex = ax + k * (A.EYE_SPACING * A.EYE_D * ppc * scale) / 2
            d.ellipse((ex - r, ay - r, ex + r, ay + r), fill=(255, 255, 255), outline=(0, 0, 0))
            d.ellipse((ex - r * .45, ay - r * .45, ex + r * .45, ay + r * .45), fill=(0, 0, 0))
        d.ellipse((ax - 2.5, ay - 2.5, ax + 2.5, ay + 2.5), fill=(230, 20, 20))
        d.text((cx + 5, cy + 3), f"{g} {a.method.replace('plateau_', '')}", fill=(40, 40, 40),
               font=lf)
        if font.legible and not font.legible.get(g, True):
            d.rectangle((cx + 1, cy + 1, cx + cell - 2, cy + cell - 2), outline=(230, 20, 20),
                        width=3)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out


def recolor_sprite(path: Path, colour: str, bg=BG) -> np.ndarray:
    D, S, a = load_sprite(path)
    rgb = np.clip(hex_to_linear(colour)[None, None, :] * D[..., None] + S[..., None], 0, 1)
    srgb = linear_to_srgb(rgb) * 255
    out = srgb * a[..., None] + np.array(bg, np.float32) * (1 - a[..., None])
    return out.astype(np.uint8)


def rendered_sheet(font_id: str, out: Path, view: str = "front", tile: int = 300) -> Path:
    root = letters_root() / font_id
    metas = sorted(root.glob("*/meta.json"))
    cols = min(len(metas), 6) or 1
    rows = (len(metas) + cols - 1) // cols
    sheet = np.full((rows * tile, cols * tile, 3), BG, np.uint8)
    palette = ["#e01b1b", "#22d622", "#3030e8", "#e01b9a", "#ff6a00", "#8a25e0"]
    for i, mp in enumerate(metas):
        meta = json.loads(mp.read_text("utf-8"))
        v = meta["views"].get(view)
        if not v:
            continue
        img = recolor_sprite(mp.parent / v["file"], palette[i % len(palette)])
        s = (tile - 20) / max(img.shape[:2])
        small = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)),
                           interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(small)
        d = ImageDraw.Draw(pil)
        hx, hy = v["head_px"][0] * s, v["head_px"][1] * s
        r = A.EYE_D * v["cap_px"] * s / 2
        for k in (-1, 1):
            ex = hx + k * (A.EYE_SPACING * A.EYE_D * v["cap_px"] * s) / 2
            d.ellipse((ex - r, hy - r, ex + r, hy + r), fill=(255, 255, 255), outline=(0, 0, 0))
        d.ellipse((hx - 3, hy - 3, hx + 3, hy + 3), fill=(0, 0, 0))
        ox, oy = v["origin_px"][0] * s, v["origin_px"][1] * s
        d.line((ox - 8, oy, ox + 8, oy), fill=(0, 0, 255), width=2)
        d.text((4, 2), f"{meta['glyph']} {view}", fill=(0, 0, 0), font=_label_font(14))
        arr = np.asarray(pil)
        y0, x0 = (i // cols) * tile + 10, (i % cols) * tile + (tile - arr.shape[1]) // 2
        sheet[y0:y0 + arr.shape[0], x0:x0 + arr.shape[1]] = arr
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet[..., ::-1])
    return out


def recolor_proof(font_id: str, glyph: str, out: Path, tile: int = 260) -> Path:
    pals = load_palettes(ROOT / "catalog/palettes.yaml").palettes
    colours = [p.colors[0] for p in pals][:10]
    path = sprite_path(font_id, glyph, "front")
    tiles = []
    for c in colours:
        img = recolor_sprite(path, c)
        s = (tile - 20) / max(img.shape[:2])
        t = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)),
                       interpolation=cv2.INTER_AREA)
        canvas = np.full((tile, tile, 3), BG, np.uint8)
        y0, x0 = (tile - t.shape[0]) // 2, (tile - t.shape[1]) // 2
        canvas[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
        cv2.putText(canvas, c, (8, tile - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(canvas)
    rows = [np.hstack(tiles[:5]), np.hstack(tiles[5:10])]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows)[..., ::-1])
    return out


def contact_sheets(font_ids: list[str] | None = None, out_dir: Path | None = None) -> list[Path]:
    out_dir = out_dir or ROOT / "out/review"
    fonts = load_fonts(ROOT / "catalog/fonts.yaml")
    made = []
    for f in fonts.fonts:
        if font_ids and f.id not in font_ids:
            continue
        made.append(anchor_sheet(f.id, out_dir / f"anchors_{f.id}.png"))
        if list((letters_root() / f.id).glob("*/meta.json")):
            made.append(rendered_sheet(f.id, out_dir / f"rendered_{f.id}.png"))
    return made
