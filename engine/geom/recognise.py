"""Object recognisability check (spec v3 section 3 identity rules, M6): "this shape must still read as that word".

No ML. Every built object is judged against the word's *identity rules* in ``catalog/identity.yaml`` (hand-authored, like a grammar's
identity constraints - they say what makes an apple an apple, not how it looks that day):

  * parts       - which named parts must exist and how many (an eagle has two wings and a beak; a motorcycle two wheels),
  * relations   - how parts sit relative to each other (head above body, beak in front of the head, tail behind the body),
  * views       - silhouette descriptors of the merged mesh seen from the front, the side and the top (aspect, fill ratio, solidity,
                  protrusion count, holes, left-right symmetry, top-heaviness) must lie inside ranges.

``check`` returns the list of failed rules (empty = recognisable). ``Grammar.build`` redraws the micro variation up to a few times when a
rule fails; ``tests/test_recognise.py`` measures first-try pass rates and the cross-word separability of the descriptors."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import yaml

from engine.config import ROOT
from engine.geom.grammar import Built

IDENTITY_PATH = ROOT / "catalog" / "identity.yaml"
PX = 128                            # silhouette resolution
SAMPLE_DENSITY, SAMPLE_MAX = 1.6, 400        # rasteriser: sample points per px^2 of a triangle, cap per triangle
DEFECT_DEPTH = 0.07                 # convexity defect (protrusion gap) depth, fraction of the larger silhouette side
HOLE_MIN = 0.004                    # hole area, fraction of the bounding box
VIEWS = {"front": (0, 1), "side": (2, 1), "top": (0, 2)}            # (horizontal axis, vertical axis) of the projection
METRICS = ("aspect", "fill", "solidity", "extremities", "holes", "symmetry", "mass_top")


@lru_cache(maxsize=1)
def load_rules() -> dict:
    return yaml.safe_load(IDENTITY_PATH.read_text("utf-8")) or {}


def rules_for(word: str, grammar: str | None = None) -> dict | None:
    """Rules of one word, else the default rules of its grammar (``_grammar_<name>`` blocks), else None."""
    r = load_rules()
    key = word.lower().replace(" ", "").replace("-", "")
    block = r.get(key) or r.get(word.lower()) or (r.get(f"_grammar_{grammar}") if grammar else None)
    for _ in range(4):                                              # ``same_as: <other block>`` links (phrases share their kind's rules)
        if not isinstance(block, dict) or "same_as" not in block:
            break
        block = r.get(block["same_as"]) or r.get(str(block["same_as"]).replace("-", ""))
    return block


# ───────────────────────── silhouettes ─────────────────────────
def view_mask(pos: np.ndarray, idx: np.ndarray, h_axis: int, v_axis: int, px: int = PX) -> tuple[np.ndarray, float, float]:
    """Binary silhouette of the triangles projected on two axes, cropped to its bounding box, plus the world extents (w, h)."""
    p = pos[:, [h_axis, v_axis]].astype(np.float64)
    lo, hi = p.min(0), p.max(0)
    ext = np.maximum(hi - lo, 1e-9)
    scale = (px - 2) / float(ext.max())
    q = (p - lo) * scale + 1.0
    q[:, 1] = (ext[1] * scale + 2.0) - q[:, 1]
    w, h = int(np.ceil(ext[0] * scale + 2)), int(np.ceil(ext[1] * scale + 2))
    img = np.zeros((h, w), np.uint8)
    # Rasterise by sampling points inside every triangle (vectorised; deterministic), then close pinholes. cv2.fillPoly is not used:
    # it applies an even-odd rule, so overlapping front/back faces would cancel each other.
    a, b, c = q[idx[:, 0]], q[idx[:, 1]], q[idx[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    n = np.minimum(np.ceil(area * SAMPLE_DENSITY).astype(np.int64) + 3, SAMPLE_MAX)
    tri = np.repeat(np.arange(len(idx)), n)
    r = np.random.default_rng(0).random((len(tri), 2))
    flip = r.sum(1) > 1.0
    r[flip] = 1.0 - r[flip]
    pts = a[tri] + r[:, :1] * (b[tri] - a[tri]) + r[:, 1:] * (c[tri] - a[tri])
    xi, yi = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1), np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
    img[yi, xi] = 255
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return img > 0, float(ext[0]), float(ext[1])


def descriptors(mask: np.ndarray, ext_w: float, ext_h: float) -> dict:
    """Scale- and position-invariant shape numbers of one silhouette."""
    area = float(mask.sum())
    h, w = mask.shape
    out = {"aspect": ext_w / max(ext_h, 1e-9), "fill": area / max(h * w, 1)}
    m8 = mask.astype(np.uint8)
    cnts, hier = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {**out, "solidity": 1.0, "extremities": 0, "holes": 0, "symmetry": 1.0, "mass_top": 0.33}
    big = max(range(len(cnts)), key=lambda i: cv2.contourArea(cnts[i]) if hier[0][i][3] < 0 else -1)
    hull = cv2.convexHull(cnts[big])
    out["solidity"] = area / max(float(cv2.contourArea(hull)), 1.0)
    n_ext = 0
    hi_idx = cv2.convexHull(cnts[big], returnPoints=False)
    if hi_idx is not None and len(hi_idx) > 3 and len(cnts[big]) > 3:
        try:
            d = cv2.convexityDefects(cnts[big], hi_idx)
        except cv2.error:
            d = None
        if d is not None:
            n_ext = int(sum(1 for x in d.reshape(-1, 4)[:, 3] / 256.0 if x >= DEFECT_DEPTH * max(h, w)))
    out["extremities"] = n_ext + 1                                   # protrusions = deep gaps + 1
    out["holes"] = int(sum(1 for i in range(len(cnts)) if hier[0][i][3] >= 0 and cv2.contourArea(cnts[i]) >= HOLE_MIN * h * w))
    out["symmetry"] = float((mask & mask[:, ::-1]).sum() / max((mask | mask[:, ::-1]).sum(), 1))
    out["mass_top"] = float(mask[: max(h // 3, 1)].sum() / max(area, 1.0))
    return out


def view_descriptors(built: Built) -> dict[str, dict]:
    m = built.merged()
    out = {}
    for name, (a, b) in VIEWS.items():
        mask, ew, eh = view_mask(m.pos, m.idx, a, b)
        out[name] = descriptors(mask, ew, eh)
    return out


def feature_vector(desc: dict[str, dict]) -> np.ndarray:
    return np.array([float(desc[v][k]) for v in VIEWS for k in METRICS])


# ───────────────────────── parts ─────────────────────────
def part_stats(built: Built) -> dict[str, dict]:
    groups: dict[str, list] = {}
    for p in built.parts:
        if p.mesh.n_triangles:
            groups.setdefault(p.name, []).append(p.mesh)
    out = {}
    for name, meshes in groups.items():
        lo = np.min([m.pos.min(0) for m in meshes], axis=0)
        hi = np.max([m.pos.max(0) for m in meshes], axis=0)
        out[name] = {"count": len(meshes), "centre": (lo + hi) / 2, "size": hi - lo, "lo": lo, "hi": hi}
    return out


REL_AXIS = {"above": (1, 1), "below": (1, -1), "front": (2, 1), "behind": (2, -1)}


def _rel(stats: dict, rule: str) -> str | None:
    """Rule text ``"A above B"`` / ``"A front B"`` / ``"A wider B"`` ... -> failure message or None."""
    a, op, b = rule.split()
    if a not in stats or b not in stats:
        return f"relation '{rule}': part missing"
    A, B = stats[a], stats[b]
    if op in REL_AXIS:
        ax, sg = REL_AXIS[op]
        if sg * (A["centre"][ax] - B["centre"][ax]) <= 0:
            return f"'{rule}' violated"
    elif op in ("wider", "taller", "longer"):
        ax = {"wider": 0, "taller": 1, "longer": 2}[op]
        if A["size"][ax] <= B["size"][ax]:
            return f"'{rule}' violated"
    elif op == "narrower":
        if A["size"][0] >= B["size"][0]:
            return f"'{rule}' violated"
    return None


# ───────────────────────── the check ─────────────────────────
def analyse(built: Built) -> dict:
    """Parts and (lazily) silhouette descriptors of one build, computed once and reused for any number of rule sets."""
    return {"built": built, "stats": part_stats(built), "desc": None}


def ref_iou(built: Built) -> float:
    """IoU of the front silhouette of the build with the reference polygon (``meta["ref_poly"]``), both fitted to their bounding boxes."""
    m = built.merged()
    mask, _w, _h = view_mask(m.pos, m.idx, 0, 1)
    poly = built.meta["ref_poly"]
    x0, y0, x1, y1 = poly.bounds
    h, w = mask.shape
    img = np.zeros((h, w), np.uint8)
    sx, sy = (w - 1) / max(x1 - x0, 1e-9), (h - 1) / max(y1 - y0, 1e-9)
    for p in getattr(poly, "geoms", [poly]):
        for ring, fill in [(p.exterior, 255)] + [(r, 0) for r in p.interiors]:
            pts = np.array([[(x - x0) * sx, (y1 - y) * sy] for x, y in ring.coords], np.int32)
            cv2.fillPoly(img, [pts], fill)
    ref = img > 0
    return float((mask & ref).sum() / max((mask | ref).sum(), 1))


def check_analysed(an: dict, word: str) -> list[str]:
    rules = rules_for(word, an["built"].meta.get("grammar"))
    if not rules:
        return []
    bad: list[str] = []
    stats = an["stats"]
    for name, (lo, hi) in (rules.get("parts") or {}).items():
        n = stats.get(name, {}).get("count", 0)
        if not lo <= n <= hi:
            bad.append(f"part '{name}' x{n} not in [{lo}, {hi}]")
    for spec in rules.get("ratios") or []:                           # proportions: {a: "leg.y", b: "body.y", range: [lo, hi]}
        (pa, aa), (pb, ab) = (spec["a"].split("."), spec["b"].split("."))
        if pa not in stats or pb not in stats:
            bad.append(f"ratio {spec['a']}/{spec['b']}: part missing")
            continue
        ax = {"x": 0, "y": 1, "z": 2}
        r = float(stats[pa]["size"][ax[aa]]) / max(float(stats[pb]["size"][ax[ab]]), 1e-9)
        lo, hi = spec["range"]
        if not lo <= r <= hi:
            bad.append(f"ratio {spec['a']}/{spec['b']}={r:.2f} not in [{lo}, {hi}]")
    only = rules.get("only")
    if only:                                                        # whitelist: a build may contain no other kind of part
        bad += [f"part '{n}' is not part of this word" for n in stats if n not in only]
    for rel in rules.get("relations") or []:
        msg = _rel(stats, rel)
        if msg:
            bad.append(msg)
    if rules.get("emoji_iou") and not bad and "ref_poly" in an["built"].meta:
        iou = ref_iou(an["built"])
        if iou < rules["emoji_iou"]:
            bad.append(f"silhouette IoU with the emoji {iou:.2f} < {rules['emoji_iou']}")
    views = rules.get("views") or {}
    if views and not bad:                               # silhouettes are only worth computing when the parts already fit
        if an["desc"] is None:
            an["desc"] = view_descriptors(an["built"])
        for view, metrics in views.items():
            for metric, (lo, hi) in metrics.items():
                v = an["desc"][view][metric]
                if not lo <= v <= hi:
                    bad.append(f"{view}.{metric}={v:.2f} not in [{lo}, {hi}]")
    return bad


def check(built: Built, word: str) -> list[str]:
    """Failed identity rules of a build ([] = it still reads as ``word``; also [] when the word has no rules)."""
    return check_analysed(analyse(built), word)


__all__ = ["analyse", "check", "check_analysed", "descriptors", "feature_vector", "load_rules", "part_stats", "rules_for", "view_descriptors", "view_mask"]
