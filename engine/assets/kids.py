"""Toy-kid part assets: pack raw Blender passes (D, S, ID) and recolour by ID at compose time.

Packed PNG (16-bit BGRA): R = D / D_SCALE, G = S, B = ID × 257 (ID 0..6), A = alpha.
Recolour: ``rgb_lin = palette_lin[ID] · D + S`` → sRGB → premultiplied (same maths as letters).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from engine.assets.pack import ALBEDO, D_SCALE, LUM
from engine.color import hex_to_linear
from engine.compose.sprites import LIN2SRGB, LRU
from engine.config import ROOT

KIDS_DIR = ROOT / "assets/kids"
ID_SKIN, ID_HAIR, ID_TOP, ID_BOTTOM, ID_SHOES, ID_ACC = 1, 2, 3, 4, 5, 6
MARGIN = 4


def pack_part(raw: Path, name: str, dest: Path) -> tuple[int, int]:
    """Pack one part; returns the crop origin (x0, y0) so meta points can be shifted."""
    diff = cv2.imread(str(raw / f"{name}_diff.png"), cv2.IMREAD_UNCHANGED)
    full = cv2.imread(str(raw / f"{name}_full.png"), cv2.IMREAD_UNCHANGED)
    idim = cv2.imread(str(raw / f"{name}_id.png"), cv2.IMREAD_UNCHANGED)
    a = full[..., 3]
    d = (diff[..., :3].astype(np.float32) / 65535.0 * LUM).sum(-1) / ALBEDO
    f = (full[..., :3].astype(np.float32) / 65535.0 * LUM).sum(-1)
    s = np.maximum(f - d * ALBEDO, 0.0)
    ids = idim[..., 2].astype(np.uint8) if idim.dtype == np.uint8 else (idim[..., 2] >> 8).astype(np.uint8)
    ids = np.where(idim[..., 3] > 0, ids, 0).astype(np.uint8)
    # AA mismatch: alpha>0 but unfilled ID → grow IDs outward a few pixels
    for _ in range(3):
        need = (a > 0) & (ids == 0)
        if not need.any():
            break
        grown = cv2.dilate(ids, np.ones((3, 3), np.uint8))
        ids = np.where(need, grown, ids)
    out = np.zeros(a.shape + (4,), np.uint16)
    out[..., 2] = np.clip(d / D_SCALE, 0, 1) * 65535 + 0.5
    out[..., 1] = np.clip(s, 0, 1) * 65535 + 0.5
    out[..., 0] = ids.astype(np.uint16) * 257
    out[..., 3] = a
    ys, xs = np.where(a > 0)
    x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + 1 + MARGIN, a.shape[1])
    y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + 1 + MARGIN, a.shape[0])
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), np.ascontiguousarray(out[y0:y1, x0:x1]))
    return int(x0), int(y0)


def pack_all(prop: str | None = None) -> int:
    """(Re)pack every raw part into assets/kids/<prop>/<part>.png + fix meta to crop coordinates."""
    meta_p = KIDS_DIR / "meta.json"
    meta = json.loads(meta_p.read_text("utf-8"))
    n = 0
    for pr, pm in meta["props"].items():
        if prop and pr != prop:
            continue
        for name, ent in pm["parts"].items():
            dest = KIDS_DIR / pr / f"{name}.png"
            if ent.get("packed") and dest.exists():
                continue
            x0, y0 = pack_part(KIDS_DIR / "_raw" / pr, name, dest)
            for k, v in list(ent.items()):
                if isinstance(v, list) and len(v) == 2:
                    ent[k] = [v[0] - x0, v[1] - y0]
            ent["packed"] = True
            n += 1
    meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return n


@dataclass(frozen=True)
class Palette:
    skin: str
    hair: str
    top: str
    bottom: str
    shoes: str
    acc: str

    def lut(self) -> np.ndarray:
        cols = [(0, 0, 0), self.skin, self.hair, self.top, self.bottom, self.shoes, self.acc]
        return np.array([hex_to_linear(c) if isinstance(c, str) else c for c in cols], np.float32)


class KidParts:
    """Loads parts of one proportion, scaled so that 1 BU = ``px_per_bu`` pixels, recolours + caches."""

    def __init__(self, prop: str, px_per_bu: float, budget_mb: int = 300):
        self.prop = prop
        meta = json.loads((KIDS_DIR / "meta.json").read_text("utf-8"))
        self.k = meta["k"]
        self.params = meta["props"][prop]["params"]
        self.meta = meta["props"][prop]["parts"]
        self.s = px_per_bu / self.k
        self.cache = LRU(budget_mb * 2**20)
        self._raw: dict[str, tuple] = {}
        self._has: dict[str, bool] = {}

    def has(self, name: str) -> bool:
        if name not in self._has:                       # one stat per part, ever
            self._has[name] = name in self.meta and (KIDS_DIR / self.prop / f"{name}.png").exists()
        return self._has[name]

    def _load(self, name: str):
        if name not in self._raw:
            im = cv2.imread(str(KIDS_DIR / self.prop / f"{name}.png"), cv2.IMREAD_UNCHANGED)
            a = im[..., 3].astype(np.float32) / 65535.0
            d = im[..., 2].astype(np.float32) / 65535.0 * D_SCALE
            sp = im[..., 1].astype(np.float32) / 65535.0
            ids = (im[..., 0] // 257).astype(np.uint8)
            w, h = max(int(round(im.shape[1] * self.s)), 1), max(int(round(im.shape[0] * self.s)), 1)
            self._raw[name] = (cv2.resize(d * a, (w, h), interpolation=cv2.INTER_AREA),
                               cv2.resize(sp * a, (w, h), interpolation=cv2.INTER_AREA),
                               cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA),
                               cv2.resize(ids, (w, h), interpolation=cv2.INTER_NEAREST))
        return self._raw[name]

    def point(self, name: str, key: str) -> tuple[float, float]:
        v = self.meta[name][key]
        return v[0] * self.s, v[1] * self.s

    def get(self, name: str, pal: Palette, flip: bool = False) -> np.ndarray:
        """Premultiplied uint8 RGBA, recoloured."""
        ck = (name, pal, flip)
        hit = self.cache.get(ck)
        if hit is not None:
            return hit.img
        da, sa, a, ids = self._load(name)
        lut = pal.lut()
        col = lut[np.clip(ids, 0, 6)]
        lin = (col * da[..., None] + sa[..., None]) / np.maximum(a, 1e-4)[..., None]
        idx = np.clip(lin * 4096 + 0.5, 0, 4096).astype(np.int32)
        srgb = LIN2SRGB[idx]
        rgb = np.clip(srgb * a[..., None] + 0.5, 0, 255).astype(np.uint8)
        img = np.dstack([rgb, np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)])
        if flip:
            img = img[:, ::-1].copy()

        class _H:                                   # LRU wants .img
            pass
        h = _H()
        h.img = img
        self.cache.put(ck, h, img.nbytes)
        return img
