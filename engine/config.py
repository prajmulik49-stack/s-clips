"""Config loading and the timing-grid invariants (spec §2).

Every module gets paths and the frame grid from here so the "timing grid" is defined once.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Grid:
    """Beat/bar frame grid. ``fps * 60 / bpm`` must be an integer (spec §2)."""

    fps: int = 30
    bpm: int = 120
    beats_per_bar: int = 4

    def __post_init__(self) -> None:
        if (self.fps * 60) % self.bpm != 0:
            raise ValueError(
                f"fps*60/bpm must be an integer (fps={self.fps}, bpm={self.bpm}) — "
                "beat-snapping would drift"
            )

    @property
    def frames_per_beat(self) -> int:
        return self.fps * 60 // self.bpm

    @property
    def frames_per_bar(self) -> int:
        return self.frames_per_beat * self.beats_per_bar

    @property
    def seconds_per_bar(self) -> float:
        return self.frames_per_bar / self.fps

    def beat_frame(self, beat: int | float) -> int:
        return int(round(beat * self.frames_per_beat))

    def bar_frame(self, bar: int | float) -> int:
        return int(round(bar * self.frames_per_bar))


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def cfg() -> dict:
    return load_config()


def grid_from_config(c: dict | None = None) -> Grid:
    c = c or cfg()
    return Grid(fps=int(c["fps"]), bpm=int(c["bpm"]))


_EXE_HINTS: dict[str, list[str]] = {
    "ffmpeg": [
        "C:/ffmpeg/bin/ffmpeg.exe",
        "~/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe",
        "~/Downloads/ffmpeg*/ffmpeg*/bin/ffmpeg.exe",
        "~/Downloads/ffmpeg*/bin/ffmpeg.exe",
    ],
    "ffprobe": [
        "C:/ffmpeg/bin/ffprobe.exe",
        "~/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/ffmpeg-*/bin/ffprobe.exe",
        "~/Downloads/ffmpeg*/ffmpeg*/bin/ffprobe.exe",
        "~/Downloads/ffmpeg*/bin/ffprobe.exe",
    ],
    "tesseract": ["C:/Program Files/Tesseract-OCR/tesseract.exe"],
}


def find_exe(name: str) -> str | None:
    """PATH lookup, then well-known install dirs (a shell-launched Python may lack PATH entries)."""
    import glob
    import shutil

    hit = shutil.which(name)
    if hit:
        return hit
    for pattern in _EXE_HINTS.get(name, []):
        pattern = str(Path(pattern).expanduser())
        found = sorted(glob.glob(pattern))
        if found:
            return found[-1]
    return None


def rel(p: str | Path) -> Path:
    """Resolve a path relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def video_seed(video_index: int, salt: str | None = None) -> int:
    """seed = int(sha256(f"{CHANNEL_SALT}:{video_index}").hexdigest()[:16], 16) (spec §8)."""
    salt = salt if salt is not None else cfg()["channel_salt"]
    return int(hashlib.sha256(f"{salt}:{video_index}".encode()).hexdigest()[:16], 16)


def make_rng(seed: int) -> np.random.Generator:
    """The only sanctioned source of randomness: an explicit seeded PCG64."""
    return np.random.Generator(np.random.PCG64(seed))


def sub_rng(seed: int, *labels: str | int) -> np.random.Generator:
    """Independent stream for a (seed, labels...) pair — draw order cannot leak between users."""
    h = hashlib.sha256(":".join([str(seed), *map(str, labels)]).encode()).hexdigest()[:16]
    return make_rng(int(h, 16))
