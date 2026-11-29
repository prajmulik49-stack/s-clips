"""Vocabulary harvest: every object name sung in the songs of music/ ("X is for <name>"), multi-word names kept whole.

Transcripts come from the analysis cache (``tools/harvest_lyrics.py`` fills it). Writes ``.work/vocab.json``: name -> {letter, songs, count, known}.

    PYTHONPATH=. python tools/harvest_vocab.py
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from engine.lexicon import load_lexicon  # noqa: E402
from engine.make3.run import AUDIO_SUFFIXES, MUSIC_DIR  # noqa: E402
from engine.music.analysis import analyze_music  # noqa: E402
from engine.music.lyrics import find_lyric_blocks  # noqa: E402


def main() -> None:
    lex = load_lexicon()
    vocab: dict[str, dict] = defaultdict(lambda: {"letter": "", "songs": [], "count": 0, "known": False, "raw": []})
    per_song = {}
    for f in sorted(MUSIC_DIR.glob("*"), key=lambda p: (len(p.stem), p.stem)):
        if f.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        mm = analyze_music(f, log=lambda *a: None)
        blocks = find_lyric_blocks(mm.words, lex)
        per_song[f.name] = [(b.letter, b.word) for b in blocks if b.pass_index == 0]
        for b in blocks:
            v = vocab[b.word]
            v["letter"] = b.letter
            v["count"] += 1
            v["known"] = b.entry.known
            if f.name not in v["songs"]:
                v["songs"].append(f.name)
            if b.sung_word.lower() != b.word:
                v["raw"].append(b.sung_word)
    out = ROOT / ".work" / "vocab.json"
    out.write_text(json.dumps({"vocab": vocab, "per_song": per_song}, indent=1), encoding="utf-8")
    known = sum(v["known"] for v in vocab.values())
    print(f"{len(per_song)} songs, {len(vocab)} distinct names ({known} already in the lexicon, {len(vocab) - known} new) -> {out}")
    for s, bl in per_song.items():
        letters = "".join(sorted({a for a, _ in bl}))
        print(f"  {s}: {len(bl)} blocks, letters {letters}")


if __name__ == "__main__":
    main()
