"""Contact sheets laid out like the reference (spec §13.7, CLAUDE_CODE_PROMPT M2.4).

``reference/block_B_5fps.jpg`` is 8 columns of 320×180 tiles at 5 fps (40 frames = 8 s). We sample
our video the same way and can stack both for a visual side-by-side.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def video_sheet(video: Path, out: Path, fps: float = 5.0, cols: int = 8, tile=(320, 180),
                max_frames: int | None = None) -> Path:
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = vfps / fps
    idx = [int(round(i * step)) for i in range(int(n / step) + 1) if int(round(i * step)) < n]
    if max_frames:
        idx = idx[:max_frames]
    rows = (len(idx) + cols - 1) // cols
    sheet = np.zeros((rows * tile[1], cols * tile[0], 3), np.uint8)
    for k, fi in enumerate(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, im = cap.read()
        if not ok:
            continue
        r, c = divmod(k, cols)
        sheet[r * tile[1]:(r + 1) * tile[1], c * tile[0]:(c + 1) * tile[0]] = cv2.resize(
            im, tile, interpolation=cv2.INTER_AREA)
    cap.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out


def side_by_side(ref_sheet: Path, our_sheet: Path, out: Path, labels=("REFERENCE", "OURS")) -> Path:
    a, b = cv2.imread(str(ref_sheet)), cv2.imread(str(our_sheet))
    w = max(a.shape[1], b.shape[1])

    def fit(im: np.ndarray) -> np.ndarray:
        if im.shape[1] != w:
            s = w / im.shape[1]
            im = cv2.resize(im, (w, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        return im

    a, b = fit(a), fit(b)
    bar = np.full((34, w, 3), 245, np.uint8)
    parts = []
    for im, lab in ((a, labels[0]), (b, labels[1])):
        t = bar.copy()
        cv2.putText(t, lab, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        parts += [t, im]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(parts), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out
