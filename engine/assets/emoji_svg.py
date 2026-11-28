"""Noto/Fluent emoji SVG → flat-colour layered SVG for Blender (spec §4.4 builder 1, Emoji Toy Forge).

Blender's SVG importer ignores gradients, so each ``url(#grad)`` fill is flattened to the gradient's
**dominant stop** (the stop covering the largest share of the offset range — "largest area").
Output keeps path order (= z-stack order) and drops everything the importer cannot use (defs,
clip paths, strokes, filters). Pure Python: importable and unit-tested outside Blender.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from engine.config import ROOT

NS = "{http://www.w3.org/2000/svg}"
NOTO_SVG = ROOT / "assets/emoji/noto/2D/svg"


def noto_path(codepoint: str) -> Path:
    return NOTO_SVG / f"emoji_u{codepoint.replace('-', '_')}.svg"


def _num(v: str | None, default: float = 0.0) -> float:
    if v is None:
        return default
    v = v.strip()
    return float(v[:-1]) / 100 if v.endswith("%") else float(v)


def dominant_stop(grad: ET.Element, gradients: dict[str, ET.Element]) -> str:
    """Colour of the stop that covers the largest part of [0, 1] (nearest-stop partition)."""
    stops = grad.findall(f"{NS}stop")
    if not stops and grad.get("{http://www.w3.org/1999/xlink}href", grad.get("href", "")).startswith("#"):
        ref = gradients.get(grad.get("{http://www.w3.org/1999/xlink}href", grad.get("href"))[1:])
        if ref is not None:
            return dominant_stop(ref, gradients)
    if not stops:
        return "#808080"
    pts = []
    for s in stops:
        col = s.get("stop-color")
        if col is None:
            m = re.search(r"stop-color\s*:\s*([^;]+)", s.get("style", ""))
            col = m.group(1).strip() if m else "#808080"
        pts.append((_num(s.get("offset"), 0.0), col))
    pts.sort(key=lambda t: t[0])
    best, best_w = pts[0][1], -1.0
    for i, (off, col) in enumerate(pts):
        lo = 0.0 if i == 0 else (pts[i - 1][0] + off) / 2
        hi = 1.0 if i == len(pts) - 1 else (off + pts[i + 1][0]) / 2
        w = hi - lo
        if w > best_w + 1e-9:
            best, best_w = col, w
    return best


def _fill_of(el: ET.Element) -> str | None:
    f = el.get("fill")
    if f is None:
        m = re.search(r"fill\s*:\s*([^;]+)", el.get("style", ""))
        f = m.group(1).strip() if m else None
    return f


def flatten(svg_text: str) -> tuple[str, list[dict]]:
    """Return (clean svg, layers) where layers = [{"fill": "#rrggbb", "index": i}] in z order."""
    root = ET.fromstring(svg_text)
    grads = {g.get("id"): g for g in root.iter() if g.tag in (f"{NS}linearGradient", f"{NS}radialGradient")}
    vb = root.get("viewBox", "0 0 128 128")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="128" height="128">']
    layers: list[dict] = []

    def walk(el: ET.Element, inherited: str | None) -> None:
        for ch in el:
            tag = ch.tag.replace(NS, "")
            if tag in ("defs", "clipPath", "mask", "filter", "style", "title", "desc"):
                continue
            fill = _fill_of(ch) or inherited
            if tag == "g":
                walk(ch, fill)
            elif tag in ("path", "circle", "ellipse", "rect", "polygon") and fill not in (None, "none"):
                if fill.startswith("url(#"):
                    g = grads.get(fill[5:].rstrip(")"))
                    fill = dominant_stop(g, grads) if g is not None else "#808080"
                if tag == "path" and not ch.get("d"):
                    continue
                attrs = {k: v for k, v in ch.attrib.items()
                         if k in ("d", "cx", "cy", "r", "rx", "ry", "x", "y", "width", "height",
                                  "points", "transform")}
                a = " ".join(f'{k}="{v}"' for k, v in attrs.items())
                out.append(f'<{tag} {a} fill="{fill}" stroke="none"/>')
                layers.append({"fill": fill, "index": len(layers), "tag": tag})
    walk(root, None)
    out.append("</svg>")
    return "\n".join(out), layers


def clean_svg(codepoint_or_path: str | Path, dest: Path) -> list[dict]:
    p = Path(codepoint_or_path)
    if not p.exists():
        p = noto_path(str(codepoint_or_path))
    text, layers = flatten(p.read_text("utf-8"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return layers
