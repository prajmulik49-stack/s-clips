"""Transcribe every song of music/ (cached by content hash) and print the raw transcript; the vocabulary harvest reads these caches.

    PYTHONPATH=. python tools/harvest_lyrics.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from engine.make3.run import AUDIO_SUFFIXES, MUSIC_DIR  # noqa: E402
from engine.music.analysis import analyze_music  # noqa: E402


def main() -> None:
    out = ROOT / ".work" / "lyrics"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(MUSIC_DIR.glob("*"), key=lambda p: (len(p.stem), p.stem)):
        if f.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        mm = analyze_music(f, log=lambda *a: None)
        text = " ".join(w["text"] for w in mm.words)
        (out / f"{f.stem}.txt").write_text(text, encoding="utf-8")
        print(f"{f.name}: {mm.duration:.0f}s, {len(mm.words)} words", flush=True)


if __name__ == "__main__":
    main()
