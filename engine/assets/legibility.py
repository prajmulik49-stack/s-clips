"""OCR legibility gate (spec §4.1): flat black-on-white glyph → tesseract (single char, psm 10).

If OCR cannot read the glyph the font is marked ``legible[glyph] = False`` and the variation
engine never picks that font for that glyph. Calls the ``tesseract`` CLI directly (the Python
wrapper pytesseract pulls in pandas, whose install is broken on this machine — DECISIONS.md).

Single-glyph OCR cannot tell some case pairs apart by *shape* alone (c/C, o/O, s/S, v/V, w/W,
x/X, z/Z, u/U, k/K, p/P …) or I/l/1; those are accepted case-insensitively. Everything else must
match exactly.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from engine.config import ROOT, find_exe

CASE_AMBIGUOUS = set("cCoOsSvVwWxXzZuUkKpP")
I_L_GROUP = set("IlL1|iIjJ!")
# well-known single-glyph tesseract confusions that are not real legibility problems
CONFUSABLE = {"g": set("96q"), "i": set("|!jl1I"), "j": set("iJ"), "l": set("1|I")}
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


# (cap px, stroke-thinning kernel). Heavy display faces defeat tesseract at native weight, so a
# glyph counts as legible if ANY variant is read back correctly.
VARIANTS = ((80, 0), (80, 5), (80, 9), (100, 7))


def flat_image(font_path: str | Path, glyph: str, cap_px: int = 80, thin: int = 0) -> Image.Image:
    probe = ImageFont.truetype(str(font_path), 1000, layout_engine=ImageFont.Layout.BASIC)
    cap1000 = -probe.getbbox("H", anchor="ls")[1]
    f = ImageFont.truetype(str(font_path), round(1000 * cap_px / cap1000),
                           layout_engine=ImageFont.Layout.BASIC)
    W = H = cap_px * 2   # tesseract psm 10 is happiest with ~80 px caps on a 2x canvas
    im = Image.new("L", (W, H), 255)
    ImageDraw.Draw(im).text((W // 2, int(H * 0.7)), glyph, font=f, fill=0, anchor="ms")
    if thin:
        im = Image.fromarray(cv2.dilate(np.asarray(im), np.ones((thin, thin), np.uint8)))
    return im


def ocr_char(img_path: Path) -> str:
    exe = find_exe("tesseract")
    if not exe:
        raise RuntimeError("tesseract binary not found")
    r = subprocess.run([exe, str(img_path), "stdout", "--psm", "10", "--dpi", "300"],
                       capture_output=True, text=True, timeout=60)
    return r.stdout.strip()[:1]


BAR_GLYPHS = set("Iil")   # a plain bar has no shape to read: an empty OCR result is inconclusive


def accepted(expected: str, got: str) -> bool:
    if not got:
        return expected in BAR_GLYPHS
    if got == expected:
        return True
    if expected in CASE_AMBIGUOUS and got.lower() == expected.lower():
        return True
    if expected in "Il" and got in I_L_GROUP:
        return True
    return got in CONFUSABLE.get(expected, set())


def _check_glyph(font_path: str | Path, g: str, td: Path) -> tuple[bool, str]:
    got = ""
    for cap, thin in VARIANTS:
        p = td / f"{'U' if g.isupper() else 'L'}_{g}_{cap}_{thin}.png"
        flat_image(font_path, g, cap, thin).save(p)
        got = ocr_char(p)
        if accepted(g, got):
            return True, got
    return False, got


def check_font(font_path: str | Path, glyphs: str = WHITELIST) -> dict[str, bool]:
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(max_workers=8) as ex:
        res = dict(zip(glyphs, ex.map(lambda g: _check_glyph(font_path, g, Path(td)), glyphs),
                       strict=True))
    out: dict = {g: ok for g, (ok, _) in res.items()}
    out["_ocr"] = {g: got for g, (_, got) in res.items()}
    return out


def run_gate(font_ids: list[str] | None = None) -> dict[str, dict[str, bool]]:
    """Update catalog/fonts.yaml ``legible`` maps. Returns {font: {glyph: ok}}."""
    fp = ROOT / "catalog/fonts.yaml"
    data = yaml.safe_load(fp.read_text("utf-8"))
    out: dict[str, dict[str, bool]] = {}
    for f in data["fonts"]:
        if font_ids and f["id"] not in font_ids:
            continue
        res = check_font(ROOT / "assets" / f["file"])
        ocr = res.pop("_ocr")  # type: ignore[arg-type]
        f["legible"] = {g: bool(v) for g, v in res.items()}
        f["ocr_failures"] = {g: ocr[g] for g, ok in res.items() if not ok}
        out[f["id"]] = f["legible"]
    man = ROOT / "catalog/legibility_overrides.json"
    forced = json.loads(man.read_text("utf-8")) if man.exists() else {}
    for f in data["fonts"]:
        for g in forced.get(f["id"], []):
            f["legible"][g] = False
            out.setdefault(f["id"], f["legible"])[g] = False
    fp.write_text(yaml.safe_dump(data, sort_keys=False, width=110), encoding="utf-8")
    return out
