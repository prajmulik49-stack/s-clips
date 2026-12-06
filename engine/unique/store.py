"""Persistent history of every genome ever used + perceptual fingerprints, in ``registry.sqlite`` (spec v3 section 1).

Only small numbers are stored (a parameter vector and a 64-bit hash per object) - never meshes or sprites.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np

from engine.config import ROOT
from engine.unique import genome as G

DB = ROOT / "registry.sqlite"
HISTORY_WINDOW = 2000          # genomes of one (kind, word, grammar) a new pick is compared against: the most recent ones (keeps planning O(1) per video)
KIND_WINDOW: dict[str, int] = {}                 # per-kind overrides of HISTORY_WINDOW (camera and motion use the full 2,000 too)


def window_of(kind: str) -> int:
    return KIND_WINDOW.get(kind, HISTORY_WINDOW)


def _path(path: Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(os.environ["ABC_REGISTRY_DB"]) if os.environ.get("ABC_REGISTRY_DB") else DB


class GenomeStore:
    def __init__(self, path: Path | None = None):
        self.path = _path(path)
        self.con = sqlite3.connect(str(self.path))
        self.con.execute("""CREATE TABLE IF NOT EXISTS genomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, video TEXT, kind TEXT, word TEXT, grammar TEXT,
            genome TEXT, vec BLOB, dhash TEXT)""")
        self.con.execute("CREATE INDEX IF NOT EXISTS genomes_word ON genomes(kind, word, grammar)")
        self.con.execute("CREATE TABLE IF NOT EXISTS music_use (sha TEXT PRIMARY KEY, path TEXT, last_used REAL, uses INTEGER)")
        self.con.execute("CREATE TABLE IF NOT EXISTS videos (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, video TEXT, fingerprint TEXT)")
        self.con.execute("CREATE TABLE IF NOT EXISTS arrangements (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, video TEXT, "
                         "song_sha TEXT, seed INTEGER, descriptor TEXT)")
        self.con.execute("CREATE TABLE IF NOT EXISTS publish (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, video TEXT, "
                         "title TEXT, template TEXT, thumb_text TEXT)")
        self._cache: dict[tuple, np.ndarray] = {}

    def close(self) -> None:
        self.con.close()

    # ── reads ───────────────────────────────────────────────────────────────
    def history(self, kind: str, word: str, grammar: str, spec: G.Spec) -> np.ndarray:
        """All previously used vectors for (kind, word, grammar) as (N, D); rows from an older spec width are ignored."""
        key = (kind, word, grammar, spec.dim)
        if key not in self._cache:
            rows = self.con.execute("SELECT vec FROM genomes WHERE kind=? AND word=? AND grammar=?",
                                    (kind, word, grammar)).fetchall()
            vs = [np.frombuffer(r[0], np.float32).astype(np.float64) for r in rows]
            vs = [v for v in vs if len(v) == spec.dim][-window_of(kind):]
            self._cache[key] = np.stack(vs) if vs else np.zeros((0, spec.dim))
        return self._cache[key]

    def hashes(self, kind: str, word: str, last: int = 2000) -> list[int]:
        rows = self.con.execute("SELECT dhash FROM genomes WHERE kind=? AND word=? AND dhash IS NOT NULL "
                                "ORDER BY id DESC LIMIT ?", (kind, word, last)).fetchall()
        return [int(r[0], 16) for r in rows]

    def count(self, kind: str | None = None, word: str | None = None) -> int:
        q, a = "SELECT COUNT(*) FROM genomes WHERE 1=1", []
        if kind:
            q += " AND kind=?"
            a.append(kind)
        if word:
            q += " AND word=?"
            a.append(word)
        return int(self.con.execute(q, a).fetchone()[0])

    # ── writes ──────────────────────────────────────────────────────────────
    def batch(self):
        """``with store.batch():`` - every add inside commits once at the end (a video commits ~400 rows)."""
        import contextlib

        @contextlib.contextmanager
        def cm():
            self._defer = True
            try:
                yield
            finally:
                self._defer = False
                self.con.commit()
        return cm()

    def add(self, kind: str, word: str, grammar: str, spec: G.Spec, genome: G.Genome, dhash: int | None = None,
            video: str = "") -> None:
        v = G.encode(spec, genome).astype(np.float32)
        self.con.execute("INSERT INTO genomes (ts, video, kind, word, grammar, genome, vec, dhash) VALUES (?,?,?,?,?,?,?,?)",
                         (time.time(), video, kind, word, grammar, json.dumps(genome, default=_jsonable), v.tobytes(),
                          None if dhash is None else f"{dhash:016x}"))
        if not getattr(self, "_defer", False):
            self.con.commit()
        key = (kind, word, grammar, spec.dim)
        if key in self._cache:
            h = np.vstack([self._cache[key], v.astype(np.float64)[None, :]])
            self._cache[key] = h[-window_of(kind):] if len(h) > 2 * window_of(kind) else h

    def music_last_used(self, sha: str) -> float:
        r = self.con.execute("SELECT last_used FROM music_use WHERE sha=?", (sha,)).fetchone()
        return float(r[0]) if r else 0.0

    def mark_music(self, sha: str, path: str) -> None:
        self.con.execute("INSERT INTO music_use (sha, path, last_used, uses) VALUES (?,?,?,1) ON CONFLICT(sha) DO UPDATE SET last_used=?, uses=uses+1", (sha, path, time.time(), time.time()))
        self.con.commit()

    def add_video(self, video: str, fingerprint_json: str) -> None:
        self.con.execute("INSERT INTO videos (ts, video, fingerprint) VALUES (?,?,?)", (time.time(), video, fingerprint_json))
        self.con.commit()

    def add_arrangement(self, video: str, song_sha: str, seed: int, descriptor: dict) -> None:
        self.con.execute("INSERT INTO arrangements (ts, video, song_sha, seed, descriptor) VALUES (?,?,?,?,?)",
                         (time.time(), video, song_sha, int(seed), json.dumps(descriptor, sort_keys=True)))
        self.con.commit()

    def arrangements(self, song_sha: str | None = None, last: int = 300) -> list[dict]:
        """Descriptors of the most recent re-arrangements (of one song, or of all songs)."""
        if song_sha is None:
            rows = self.con.execute("SELECT descriptor FROM arrangements ORDER BY id DESC LIMIT ?", (last,)).fetchall()
        else:
            rows = self.con.execute("SELECT descriptor FROM arrangements WHERE song_sha=? ORDER BY id DESC LIMIT ?",
                                    (song_sha, last)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def add_publish(self, video: str, title: str, template: str, thumb_text: str) -> None:
        self.con.execute("INSERT INTO publish (ts, video, title, template, thumb_text) VALUES (?,?,?,?,?)",
                         (time.time(), video, title, template, thumb_text))
        self.con.commit()

    def published(self, last: int = 500) -> list[tuple[str, str, str]]:
        """(title, template, thumbnail text) of the most recent videos, newest first."""
        return [tuple(r) for r in self.con.execute("SELECT title, template, thumb_text FROM publish ORDER BY id DESC LIMIT ?",
                                                   (last,)).fetchall()]

    def videos(self, last: int = 400) -> list[str]:
        """Fingerprint JSON strings of the most recent videos."""
        return [r[0] for r in self.con.execute("SELECT fingerprint FROM videos ORDER BY id DESC LIMIT ?", (last,)).fetchall()]

    def add_memory(self, kind: str, word: str, grammar: str, spec: G.Spec, genome: G.Genome) -> None:
        """Remember a genome for this process only (planner simulations, tests) - no disk write."""
        key = (kind, word, grammar, spec.dim)
        v = G.encode(spec, genome)[None, :]
        base = self.history(kind, word, grammar, spec)
        self._cache[key] = np.vstack([base, v])


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def choose(spec: G.Spec, rng: np.random.Generator, history: np.ndarray, restrict: dict | None = None, k: int = 8
           ) -> tuple[G.Genome, float]:
    """K candidate genomes -> the one farthest (min distance) from everything used before for this word."""
    cands = [G.sample(spec, rng, restrict) for _ in range(k)]
    return G.maximin(spec, cands, history)
