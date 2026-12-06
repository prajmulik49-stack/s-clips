"""Upload kit: titles vary across videos, never over-claim, chapters follow YouTube's rules."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from engine.publish import meta

NAMES = ["apple", "ball", "cat", "dog", "egg", "fish", "goat", "hat", "igloo", "jam", "kite", "lion", "moon", "nest",
         "owl", "pig", "queen", "rain", "sun", "tree", "umbrella", "van", "whale", "fox", "yeah", "zebra"]
WORDS = list(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", NAMES, strict=True))


def _words(n: int = 26):
    return [(L, w, 4.0 + 9.0 * i) for i, (L, w) in enumerate(WORDS[:n])]


def test_titles_differ_from_history():
    hist = []
    for seed in range(30):
        t, k, _ = meta._pick_title(np.random.default_rng(seed), _words(), hist)
        assert len(t) <= meta.TITLE_MAX
        hist.insert(0, (t, k, ""))
    titles = [h[0] for h in hist]
    assert len(set(titles)) == len(titles)
    assert len({h[1] for h in hist}) >= 10          # many title shapes, not one template
    for a, b in zip(hist, hist[1:]):
        assert a[1] != b[1]                           # never the same shape twice in a row


def test_no_a_to_z_claim_for_partial_alphabet():
    for seed in range(40):
        t, _, feat = meta._pick_title(np.random.default_rng(seed), _words(12), [])
        assert "A to Z" not in t
        assert all(w.lower() not in meta.NOT_FEATURED for _, w, _ in feat)


def test_chapters_start_at_zero_and_are_ten_seconds_apart():
    ch = meta._chapters(_words(), 26 * 9.0 + 10)
    assert ch[0].startswith("0:00") and len(ch) >= 3
    secs = [int(c.split()[0].split(":")[0]) * 60 + int(c.split()[0].split(":")[1]) for c in ch]
    assert all(b - a >= meta.CHAPTER_MIN_S for a, b in zip(secs, secs[1:]))


def test_tags_fit_youtube_limit():
    rng = np.random.default_rng(3)
    feat = _words()[:3]
    tags = meta._tags(rng, feat, _words())
    assert sum(len(t) + 1 for t in tags) <= 500 and len(set(tags)) == len(tags)


def test_words_first_occurrence_only():
    def slot(letter, word, t0):
        return SimpleNamespace(lyric=SimpleNamespace(letter=letter, word=word), t0=t0)
    slots = [slot("a", "apple", 1.0), slot("A", "ant", 5.0), slot("b", "ball", 9.0)]
    assert meta._words(slots) == [("A", "apple", 1.0), ("B", "ball", 9.0)]
