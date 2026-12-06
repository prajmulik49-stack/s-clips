"""Split every song of music/ into vocals / drums / bass / other with Demucs (htdemucs_ft), once per song.

Stems are stored persistently in ``music_stems/<song sha>/`` (gitignored), with the harmony analysis next to them;
``abc make`` re-arranges from these. Songs already split are skipped. CPU only; ~2-4 min per song.

    PYTHONPATH=. python tools/separate_stems.py [--song NAME]
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from engine.make3.run import AUDIO_SUFFIXES, MUSIC_DIR  # noqa: E402
from engine.music.stems import ensure_stems  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default=None, help="only this file name of music/")
    a = ap.parse_args()
    songs = [f for f in sorted(MUSIC_DIR.glob("*"), key=lambda p: (len(p.stem), p.stem))
             if f.suffix.lower() in AUDIO_SUFFIXES and (a.song is None or f.name == a.song)]
    for f in songs:
        t0 = time.time()
        d = ensure_stems(f, log=lambda *x: print(*x, flush=True))
        print(f"{f.name}: stems + harmony in {d} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
