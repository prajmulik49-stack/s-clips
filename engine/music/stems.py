"""Persistent per-song stems (Demucs htdemucs_ft, offline, once per song) + harmony analysis.

``music_stems/<sha>/{vocals,drums,bass,other}.wav`` and ``harmony.json``. ``abc make`` never runs Demucs inside a video
build unless the song has no stems yet (then it splits it once, ~2-4 min, and keeps the result).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from engine.music.analysis import analyze_music, file_sha

ROOT = Path(__file__).resolve().parents[2]
STEMS_DIR = ROOT / "music_stems"
MODEL = "htdemucs_ft"
STEM_NAMES = ("vocals", "drums", "bass", "other")


def stems_dir(song: Path) -> Path:
    return STEMS_DIR / file_sha(song)


def has_stems(song: Path) -> bool:
    d = stems_dir(song)
    return all((d / f"{s}.wav").exists() for s in STEM_NAMES) and (d / "harmony.json").exists()


def ensure_stems(song: Path, log=print) -> Path:
    """Split (if needed) and analyse harmony (if needed). Returns the stems directory."""
    from engine.music.harmony import analyse_harmony
    d = stems_dir(song)
    if not all((d / f"{s}.wav").exists() for s in STEM_NAMES):
        d.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".work") as tmp:
            wav = Path(tmp) / "song.wav"
            from engine.compose.render import ffmpeg_exe  # ffmpeg reads the Suno MP3s with junk headers
            subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(song), "-vn", "-ac", "2", "-ar", "44100",
                            str(wav)], check=True)
            log(f"  demucs {MODEL}: {song.name} ...")
            subprocess.run([sys.executable, "-m", "demucs", "-n", MODEL, "-o", tmp, "--float32", str(wav)],
                           check=True, capture_output=True)
            out = Path(tmp) / MODEL / "song"
            for s in STEM_NAMES:
                shutil.move(str(out / f"{s}.wav"), str(d / f"{s}.wav"))
        (d / "source.txt").write_text(song.name, encoding="utf-8")
    if not (d / "harmony.json").exists():
        mm = analyze_music(song, log=lambda *a: None)
        analyse_harmony(d, mm.beatmap.beats, mm.beatmap.downbeat_phase, log=log)
    return d
