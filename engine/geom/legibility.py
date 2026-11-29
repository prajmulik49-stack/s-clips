"""Legibility gate: does a glyph still read as its letter? Render the flat outline once, OCR it with the tesseract CLI,
and cache the verdict per (font, glyph) in ``.cache/legibility.json`` (spec v3 section 2). A font whose "B" reads as "6"
is simply not offered for B."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from engine.config import ROOT, find_exe
from engine.geom.text import font_paths, glyph_geometry, has_glyph

CACHE = ROOT / ".cache" / "legibility.json"
CASE_FREE = set("cosvwxz")                     # same shape in both cases: OCR cannot (and need not) tell them apart
CONFUSABLE = [set("Il1|i!"), set("O0Qo"), set("S5s")]   # reads-as groups that are fine for the first letter's group
_mem: dict[str, bool] | None = None


def _load() -> dict[str, bool]:
    global _mem
    if _mem is None:
        _mem = json.loads(CACHE.read_text("utf-8")) if CACHE.exists() else {}
    return _mem


def _save() -> None:
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(_load(), sort_keys=True), encoding="utf-8")


def _raster(font: Path, ch: str, px: int = 200) -> Image.Image | None:
    g = glyph_geometry(str(font), ch)
    if g is None:
        return None
    minx, miny, maxx, maxy = g.bounds
    s = (px - 60) / max(maxx - minx, maxy - miny, 1e-9)
    im = Image.new("L", (px + 40, px + 40), 255)
    d = ImageDraw.Draw(im)
    polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
    ox, oy = 50, 50

    def tf(c):
        return [((x - minx) * s + ox, (maxy - y) * s + oy) for x, y in c]

    for p in polys:
        d.polygon(tf(p.exterior.coords), fill=0)
        for r in p.interiors:
            d.polygon(tf(r.coords), fill=255)
    return im


def ocr_char(im: Image.Image, size: int = 120, psm: int = 8) -> str:
    exe = find_exe("tesseract")
    if not exe:
        raise RuntimeError("tesseract not found (needed for the legibility gate)")
    im = im.resize((size, size), Image.LANCZOS)                # tesseract is unreliable on big bold single glyphs
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "g.png"
        im.save(p)
        r = subprocess.run([exe, str(p), "stdout", "--psm", str(psm), "-c",
                            "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789|"],
                           capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def reads_as(ocr: str, ch: str) -> bool:
    """True when the OCR output contains the expected letter (or a harmless look-alike: same shape in both cases,
    I/l/1, O/0)."""
    for o in ocr:
        if o == ch:
            return True
        if ch.lower() in CASE_FREE and o.lower() == ch.lower():
            return True
        if any(o in grp and ch in grp for grp in CONFUSABLE):
            return True
    return False


def verdict(font: Path, ch: str) -> tuple[bool, str]:
    """(legible, why). Accept as soon as one OCR variant reads the letter. Reject only when OCR *positively reads
    something else* and never the letter (the Sniglet 'B' that reads as '6'). Bold glyphs OCR cannot read at all are
    not contradicted, so they pass - a person reads them fine."""
    im = _raster(font, ch)
    if im is None:
        return False, "no glyph"
    thin1 = im.filter(ImageFilter.MaxFilter(5))                # thinner strokes help OCR on heavy fonts
    thin2 = im.filter(ImageFilter.MaxFilter(9))
    seen: list[str] = []
    for variant, size, psm in ((im, 120, 8), (im, 72, 8), (thin1, 120, 8), (thin1, 72, 10), (thin2, 120, 8)):
        out = ocr_char(variant, size, psm)
        if reads_as(out, ch):
            return True, out
        if out:
            seen.append(out)
    return (not seen), ("unreadable" if not seen else "reads as " + "/".join(seen))


def is_legible(font: Path, ch: str) -> bool:
    key = f"{font.stem}|{ch}"
    mem = _load()
    if key not in mem:
        mem[key] = verdict(font, ch)[0]
        _save()
    return mem[key]


OPS_CACHE = ROOT / ".cache" / "legibility_ops.json"
_ops_mem: dict[str, bool] | None = None


def reads_mask(font: Path, ch: str, bucket: str, mask) -> bool:
    """OCR verdict for an operator-reshaped letter silhouette, cached per (font, glyph, operator bucket)."""
    global _ops_mem
    if _ops_mem is None:
        _ops_mem = json.loads(OPS_CACHE.read_text("utf-8")) if OPS_CACHE.exists() else {}
    key = f"{font.stem}|{ch}|{bucket}"
    if key not in _ops_mem:
        img = Image.fromarray((~np.asarray(mask)).astype(np.uint8) * 255)          # black letter on white
        seen = []
        for variant, size, psm in ((img, 120, 8), (img.filter(ImageFilter.MaxFilter(5)), 120, 8), (img.filter(ImageFilter.MaxFilter(5)), 72, 10)):
            out = ocr_char(variant, size, psm)
            if reads_as(out, ch):
                _ops_mem[key] = True
                break
            if out:
                seen.append(out)
        else:
            _ops_mem[key] = not seen                                               # contradicted -> illegible; unreadable -> pass
        OPS_CACHE.parent.mkdir(exist_ok=True)
        OPS_CACHE.write_text(json.dumps(_ops_mem, sort_keys=True), encoding="utf-8")
    return _ops_mem[key]


_LEGIBLE: dict[tuple, list[Path]] = {}


def legible_fonts(ch: str) -> list[Path]:
    """Fonts that have the glyph and pass the OCR gate for it (memoised per process and font set)."""
    fonts = font_paths()
    key = (ch, tuple(p.stem for p in fonts))
    if key not in _LEGIBLE:
        _LEGIBLE[key] = [f for f in fonts if has_glyph(f, ch) and is_legible(f, ch)]
    return list(_LEGIBLE[key])


def check_all(chars: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", log=print) -> dict:
    res = {}
    for f in font_paths():
        ok = [c for c in chars if has_glyph(f, c) and is_legible(f, c)]
        res[f.stem] = "".join(ok)
        log(f"{f.stem:10s} {len(ok):2d}/52  missing: {''.join(c for c in chars if c not in ok)}")
    return res


__all__ = ["check_all", "is_legible", "legible_fonts", "np"]
