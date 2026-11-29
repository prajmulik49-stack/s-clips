"""Emoji support for ``emoji_extrude``: find the Noto emoji for a word and turn its SVG into coloured, z-ordered shapely polygons.

``find_emoji`` looks the word up in the Unicode emoji names (``assets/emoji/emoji-test.txt``) - exact name, singular/plural, or the
``emoji:`` field of a lexicon entry. ``layers`` flattens the gradients of the Noto SVG to their dominant stop (``engine/assets/emoji_svg.flatten``)
and converts every path / circle / ellipse / rect / polygon into a polygon with holes (even-odd rule), in SVG paint order."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.affinity import scale as shp_scale
from shapely.affinity import translate as shp_translate
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from engine.assets.emoji_svg import NS, flatten, noto_path
from engine.config import ROOT

EMOJI_TEST = ROOT / "assets" / "emoji" / "emoji-test.txt"
MIN_LAYER_AREA = 4e-4            # fraction of the picture a layer must cover to be extruded
CURVE_STEPS = 10


@lru_cache(maxsize=1)
def emoji_index() -> dict[str, str]:
    """lower-case Unicode emoji name -> codepoint string ("1f41c", "1f9d1-200d-1f680"); skin-tone variants and non-base forms are skipped."""
    out: dict[str, str] = {}
    if not EMOJI_TEST.exists():
        return out
    for line in EMOJI_TEST.read_text("utf-8").splitlines():
        if line.startswith("#") or "fully-qualified" not in line:
            continue
        m = re.match(r"([0-9A-F ]+)\s*;\s*fully-qualified\s*#\s*\S+\s+E[\d.]+\s+(.+)$", line)
        if not m or ":" in m.group(2):
            continue
        cp = "-".join(c.lower() for c in m.group(1).split() if c.lower() != "fe0f")
        if noto_path(cp).exists():
            out.setdefault(m.group(2).strip().lower(), cp)
    return out


SKIP_NAME_WORDS = {"flag", "man", "woman", "person", "people", "boy", "girl", "family", "couple", "kiss", "keycap", "button", "sign"}


@lru_cache(maxsize=1)
def _synonyms() -> dict[str, str]:
    """``catalog/emoji_synonyms.yaml``: word -> Unicode emoji name or codepoint, for names Unicode spells differently ("fire truck" -> "fire engine")."""
    import yaml
    p = ROOT / "catalog" / "emoji_synonyms.yaml"
    return {k.lower(): str(v) for k, v in (yaml.safe_load(p.read_text("utf-8")) or {}).items()} if p.exists() else {}


def find_emoji(word: str) -> str | None:
    """Codepoint of the emoji for ``word``: synonym table, exact name, singular/plural, then names ending / starting with it, then containing it
    (shortest name wins; people, flags and keycaps are never chosen by a loose match)."""
    idx = emoji_index()
    w = word.lower().strip()
    syn = _synonyms().get(w)
    if syn:
        if syn.lower() in idx:
            return idx[syn.lower()]
        if noto_path(syn).exists():
            return syn
    for cand in (w, w.rstrip("s"), w + "s", w.replace("-", " "), w.replace(" ", ""), w.replace(" ", "-")):
        if cand in idx:
            return idx[cand]
    toks = w.replace("-", " ").split()
    last = toks[-1] if toks else w
    for test in (lambda n: n.endswith(" " + w), lambda n: n.startswith(w + " "), lambda n: n.endswith(" " + last), lambda n: (" " + last + " ") in (" " + n + " ")):
        hits = [n for n in idx if test(n) and not (set(n.split()) & SKIP_NAME_WORDS)]
        if hits:
            return idx[min(hits, key=lambda n: (len(n), n))]
    return None


@dataclass
class Layer:
    rgb: tuple[float, float, float]
    geom: Polygon | MultiPolygon


def _hex_rgb(s: str) -> tuple[float, float, float]:
    s = s.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    try:
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return (0.5, 0.5, 0.5)


def _path_polygon(d: str) -> Polygon | MultiPolygon | None:
    from svgpathtools import parse_path
    try:
        path = parse_path(d)
    except Exception:  # noqa: BLE001 - a path we cannot parse is skipped, never fatal
        return None
    polys: list[Polygon] = []
    for sub in path.continuous_subpaths():
        pts: list[complex] = []
        for seg in sub:
            n = 1 if seg.__class__.__name__ == "Line" else CURVE_STEPS
            pts += [seg.point(t) for t in np.linspace(0.0, 1.0, n + 1)[:-1]]
        if len(pts) < 3:
            continue
        ring = Polygon([(p.real, p.imag) for p in pts])
        if not ring.is_valid:
            ring = ring.buffer(0)
        if not ring.is_empty and ring.area > 0:
            polys.append(ring)
    if not polys:
        return None
    polys.sort(key=lambda p: -p.area)
    acc = polys[0]
    for p in polys[1:]:                                             # even-odd: nested rings become holes
        acc = acc.symmetric_difference(p)
    return acc


def _shape(tag: str, el: ET.Element):
    g = lambda k, d=0.0: float(el.get(k, d))  # noqa: E731
    if tag == "path":
        return _path_polygon(el.get("d", ""))
    if tag == "circle":
        return Point(g("cx"), g("cy")).buffer(g("r"), 24)
    if tag == "ellipse":
        return shp_scale(Point(g("cx"), g("cy")).buffer(1.0, 24), g("rx"), g("ry"))
    if tag == "rect":
        return box(g("x"), g("y"), g("x") + g("width"), g("y") + g("height"))
    if tag == "polygon":
        pts = [float(v) for v in re.split(r"[ ,]+", el.get("points", "").strip()) if v]
        return Polygon(list(zip(pts[0::2], pts[1::2], strict=False))) if len(pts) >= 6 else None
    return None


def layers(codepoint: str) -> list[Layer]:
    """Colour layers of the emoji in paint order, normalised: x/y centred, y up, the whole picture height = 1.0."""
    text, _meta = flatten(Path(noto_path(codepoint)).read_text("utf-8"))
    root = ET.fromstring(text)
    raw: list[Layer] = []
    for el in root:
        tag = el.tag.replace(NS, "")
        geom = _shape(tag, el)
        if geom is None or geom.is_empty:
            continue
        raw.append(Layer(_hex_rgb(el.get("fill", "#808080")), geom))
    if not raw:
        return []
    allg = unary_union([layer.geom for layer in raw])
    x0, y0, x1, y1 = allg.bounds
    s = 1.0 / max(y1 - y0, x1 - x0, 1e-9)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out = []
    for layer in raw:
        g = shp_scale(shp_translate(layer.geom, -cx, -cy), s, -s, origin=(0, 0))        # flip y: SVG is y-down
        if g.area >= MIN_LAYER_AREA * (s * (x1 - x0)) * (s * (y1 - y0)):
            out.append(Layer(layer.rgb, g))
    return out


def polygons(geom) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty else []
    return [p for p in getattr(geom, "geoms", []) if isinstance(p, Polygon) and not p.is_empty]


__all__ = ["Layer", "emoji_index", "find_emoji", "layers", "polygons"]
