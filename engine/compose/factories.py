"""Picklable scene factories (``spawn`` workers rebuild their own scene — assets are never pickled)
+ a procedural placeholder stock clip for M2 (real Pexels/Pixabay clips arrive in M5).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from engine.compose.block import Assets, BeatClock, BlockScene, BlockSpec, StockClip
from engine.compose.parade import ParadeScene, ParadeSpec
from engine.compose.stage import Layout
from engine.config import ROOT


def make_assets(H: int, caption_font: str = "fredoka", budget_gb: float = 1.5) -> Assets:
    layout = Layout(W=H * 16 // 9, H=H)
    return Assets.create(layout, ROOT / f"assets/fonts/{caption_font}.ttf", budget_gb)


@dataclass
class BlockFactory:
    spec: BlockSpec
    H: int
    fps: int
    frames_per_beat: float
    n_frames: int | None = None
    caption_font: str = "fredoka"

    def __call__(self) -> BlockScene:
        assets = make_assets(self.H, self.caption_font)
        stock = None
        if self.spec.stock_path:
            stock = StockClip(self.spec.stock_path, assets.layout.W, assets.layout.H)
        return BlockScene(self.spec, assets, BeatClock(self.fps, self.frames_per_beat),
                          self.n_frames, stock)


@dataclass
class ParadeFactory:
    spec: ParadeSpec
    H: int
    fps: int
    frames_per_beat: float
    caption_font: str = "fredoka"

    def __call__(self) -> ParadeScene:
        return ParadeScene(self.spec, make_assets(self.H, self.caption_font),
                           BeatClock(self.fps, self.frames_per_beat))


def make_placeholder_stock(word_id: str, label: str, out: Path | None = None, seconds: float = 3.0,
                           W: int = 1280, H: int = 720, fps: int = 30) -> Path:
    """Obvious PLACEHOLDER clip (warm gradient, drifting blobs, big label) — never mistaken for the
    real stock footage that M5 will fetch. Deterministic (no RNG)."""
    out = out or ROOT / f"assets/stock/{word_id}/placeholder.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return out
    import subprocess

    from engine.compose.render import ffmpeg_exe
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
           "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset",
           "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    n = int(seconds * fps)
    for k in range(n):
        t = k / n
        g = 0.5 + 0.5 * np.sin(xx / W * 3.0 + yy / H * 2.0 + t * 6.28)
        img = np.dstack([40 + 90 * g, 90 + 110 * (1 - g), 200 - 60 * g]).astype(np.uint8)
        for j in range(5):
            cx = int((0.15 + 0.7 * ((j * 0.37 + t * (0.4 + 0.1 * j)) % 1.0)) * W)
            cy = int((0.2 + 0.6 * ((j * 0.23 + 0.5 * np.sin(t * 6.28 + j)) % 1.0)) * H)
            cv2.circle(img, (cx, cy), 60 + 14 * j, (255, 255, 255), -1, cv2.LINE_AA)
        img = cv2.addWeighted(img, 0.78, np.full_like(img, 255), 0.22, 0)
        cv2.putText(img, "STOCK PLACEHOLDER", (int(W * 0.12), int(H * 0.46)),
                    cv2.FONT_HERSHEY_DUPLEX, 2.4, (255, 255, 255), 6, cv2.LINE_AA)
        cv2.putText(img, f"{label}  (M5 replaces this with a real Pexels/Pixabay clip)",
                    (int(W * 0.12), int(H * 0.58)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255),
                    2, cv2.LINE_AA)
        p.stdin.write(img.tobytes())  # type: ignore[union-attr]
    p.stdin.close()  # type: ignore[union-attr]
    p.wait()
    return out
