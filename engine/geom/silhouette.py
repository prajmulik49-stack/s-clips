"""Front silhouette of a mesh (its xy projection) as a binary mask - used to judge whether an operator-bent letter still looks
like its original and, when it does not, to OCR it (engine/geom/legibility.py)."""
from __future__ import annotations

import cv2
import numpy as np

from engine.geom.mesh import Mesh

MARGIN = 0.08


def bounds_of(mesh: Mesh) -> tuple[float, float, float, float]:
    lo, hi = mesh.bbox()
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def front_mask(mesh: Mesh, bounds: tuple[float, float, float, float], px: int = 160) -> np.ndarray:
    """Boolean (px, px) mask of the mesh's xy projection in ``bounds`` (min x, min y, max x, max y), y up."""
    x0, y0, x1, y1 = bounds
    size = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    xy = (mesh.pos[:, :2].astype(np.float64) - np.array([cx, cy])) / size * px + px / 2
    xy[:, 1] = px - xy[:, 1]
    tris = xy[mesh.idx].astype(np.int32)
    img = np.zeros((px, px), np.uint8)
    cv2.fillPoly(img, list(tris), 255)
    return img > 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter, union = float((a & b).sum()), float((a | b).sum())
    return inter / union if union else 1.0
