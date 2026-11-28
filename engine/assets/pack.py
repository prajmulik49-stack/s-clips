"""Pack raw Blender light renders into the compositor's sprite format (spec §4.1).

Input  : ``{view}_diff.png`` (specular off) and ``{view}_full.png`` (specular on), linear 16-bit.
Output : one 16-bit RGBA PNG per view, cropped to the alpha bbox:
             R = D (diffuse light, luminance, / D_SCALE)    G = S (specular light, luminance)
             B = 0                                           A = alpha
Recolour at compose time:  rgb_lin = colour_lin · D + S   (engine/compose/recolor.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ALBEDO = 0.8
D_SCALE = 1.25          # stored R = D / D_SCALE so highlights > 1.0 are not clipped
MARGIN = 6

LUM = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)  # BGR order


def _read16(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.dtype != np.uint16:
        raise ValueError(f"{path} is {im.dtype}, expected 16-bit linear PNG")
    return im


def decode_diffuse(packed: np.ndarray) -> np.ndarray:
    """packed uint16 BGRA → D as float32 in light units."""
    return packed[..., 2].astype(np.float32) / 65535.0 * D_SCALE


def decode_spec(packed: np.ndarray) -> np.ndarray:
    return packed[..., 1].astype(np.float32) / 65535.0


def pack_passes(diff: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Core maths, array-level (unit-tested). Inputs uint16 BGRA, straight alpha, linear."""
    a = full[..., 3]
    d_rgb = diff[..., :3].astype(np.float32) / 65535.0
    f_rgb = full[..., :3].astype(np.float32) / 65535.0
    d_lum = (d_rgb * LUM).sum(-1)
    f_lum = (f_rgb * LUM).sum(-1)
    D = d_lum / ALBEDO
    S = np.maximum(f_lum - d_lum, 0.0)
    out = np.zeros_like(full, dtype=np.uint16)
    out[..., 2] = np.clip(D / D_SCALE, 0, 1) * 65535 + 0.5
    out[..., 1] = np.clip(S, 0, 1) * 65535 + 0.5
    out[..., 3] = a
    return out


def pack_view(raw_dir: Path, view: str, dest: Path) -> dict:
    diff, full = _read16(raw_dir / f"{view}_diff.png"), _read16(raw_dir / f"{view}_full.png")
    cam = json.loads((raw_dir / f"{view}_cam.json").read_text())
    packed = pack_passes(diff, full)
    ys, xs = np.where(packed[..., 3] > 0)
    if len(xs) == 0:
        raise ValueError(f"{raw_dir}/{view}: empty render")
    x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + 1 + MARGIN, packed.shape[1])
    y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + 1 + MARGIN, packed.shape[0])
    crop = np.ascontiguousarray(packed[y0:y1, x0:x1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), crop)
    ox, oy = cam["origin_px"]
    hx, hy = cam["head_px"]
    return {
        "file": dest.name, "size": [int(x1 - x0), int(y1 - y0)],
        "origin_px": [round(ox - x0, 2), round(oy - y0, 2)],     # baseline-centre of the glyph
        "head_px": [round(hx - x0, 2), round(hy - y0, 2)],       # eye-pair centre
        "cap_px": round(cam["cap_px_at_head"], 2),
        "yaw_deg": cam["yaw_deg"], "depth_cap": round(cam["depth"], 4),
        "d_scale": D_SCALE, "render_s": cam["render_s"],
    }


def load_sprite(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packed PNG → (D float32 HxW, S float32 HxW, alpha float32 HxW in 0..1)."""
    im = _read16(path)
    return decode_diffuse(im), decode_spec(im), im[..., 3].astype(np.float32) / 65535.0
