"""Lexicon: sung word -> procedural grammar (spec v3 pipeline step 2). ``catalog/lexicon.yaml`` lists known words; anything else
(a word the user's next Suno song sings that is not listed) is matched fuzzily (rapidfuzz) and, failing that, becomes a
``generic_toy`` built from the sung word itself - matching never fails."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from rapidfuzz import fuzz, process

from engine.config import ROOT

LEXICON_PATH = ROOT / "catalog" / "lexicon.yaml"
FALLBACK_GRAMMAR = "generic_toy"
MIN_FUZZY = 78.0                 # rapidfuzz ratio (0..100) accepted as "the same word" (ASR spelling noise)
SURE_FUZZY = 90.0                # above this the sung letter need not agree
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


@dataclass(frozen=True)
class Entry:
    word: str
    letter: str
    category: str
    grammar: str
    aliases: tuple[str, ...] = ()
    known: bool = True
    emoji: str = ""                    # Noto codepoint for emoji_extrude ("1f41c"), empty = looked up by name
    build_as: str = ""                 # the kind word handed to the grammar when the sung name is a phrase ("ice cream truck" -> "truck")

    @property
    def id(self) -> str:
        return f"{self.letter.lower()}_{norm(self.word)}"


class Lexicon:
    def __init__(self, entries: list[Entry]):
        self.entries = entries
        self.by_word = {norm(e.word): e for e in entries}
        self._keys: dict[str, Entry] = {}
        for e in entries:
            for k in (e.word, *e.aliases):
                self._keys[norm(k)] = e
        self._names = list(self._keys)

    @property
    def words(self) -> list[Entry]:
        """Alias used by the v2 lyric finder (``words.words``)."""
        return self.entries

    def for_letter(self, letter: str) -> list[Entry]:
        return [e for e in self.entries if e.letter == letter.upper()]

    def match(self, spoken: str, sung_letter: str | None = None) -> tuple[Entry, float]:
        """Best entry for a sung word and a 0..1 confidence. Unknown words give a ``generic_toy`` entry named after the word."""
        s = norm(spoken)
        if not s:
            return self.fallback("object", sung_letter or "A"), 0.0
        if s in self._keys:
            return self._keys[s], 1.0
        for name, score, _i in process.extract(s, self._names, scorer=fuzz.ratio, score_cutoff=MIN_FUZZY, limit=5):
            ent = self._keys[name]
            if sung_letter is None or ent.letter == sung_letter.upper() or score >= SURE_FUZZY:
                return ent, score / 100.0
        letter = (sung_letter or spoken[:1] or "A").upper()
        return self.fallback(spoken.strip().lower(), letter if letter in LETTERS else "A"), 0.0

    @staticmethod
    def fallback(word: str, letter: str, category: str = "object") -> Entry:
        return Entry(word=word, letter=letter, category=category, grammar=FALLBACK_GRAMMAR, known=False)


@lru_cache(maxsize=2)
def load_lexicon(path: Path | None = None) -> Lexicon:
    data = yaml.safe_load((path or LEXICON_PATH).read_text("utf-8"))["words"]
    return Lexicon([Entry(word=d["word"], letter=str(d["letter"]).upper(), category=d.get("category", "object"),
                          grammar=d.get("grammar", FALLBACK_GRAMMAR), aliases=tuple(d.get("aliases", ())), emoji=str(d.get("emoji", "")), build_as=str(d.get("build_as", ""))) for d in data])
