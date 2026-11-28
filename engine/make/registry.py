"""registry.sqlite: run history for music rotation and the variety gate (derived spec §16.2).
Never stores or touches audio files; only metadata about runs."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from engine.config import ROOT

DB = ROOT / "registry.sqlite"


def _db() -> Path:
    """registry.sqlite unless ABC_REGISTRY_DB is set (tests only)."""
    return Path(os.environ["ABC_REGISTRY_DB"]) if os.environ.get("ABC_REGISTRY_DB") else DB


def connect(path: Path | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(str(path or _db()))
    con.execute("""CREATE TABLE IF NOT EXISTS runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, seed INTEGER, song_sha TEXT, song_name TEXT,
        intro_variant TEXT, theme TEXT, cast_key TEXT, palette_key TEXT, words TEXT, out_file TEXT,
        duration REAL, qa TEXT)""")
    cols = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
    if "stock" not in cols:                                   # footage used by each run
        con.execute("ALTER TABLE runs ADD COLUMN stock TEXT")
    if "blocks" not in cols:                                  # per-block font/plate/object/colour (variety ledger)
        con.execute("ALTER TABLE runs ADD COLUMN blocks TEXT")
    return con


def record(run: dict, path: Path | None = None) -> None:
    con = connect(path)
    with con:
        con.execute("INSERT INTO runs (ts, seed, song_sha, song_name, intro_variant, theme, cast_key, palette_key, "
                    "words, out_file, duration, qa, stock, blocks) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (time.time(), run["seed"], run["song_sha"], run["song_name"], run["intro_variant"], run["theme"],
                     run["cast_key"], run["palette_key"], json.dumps(run["words"]), run["out_file"],
                     run["duration"], json.dumps(run.get("qa", {})), json.dumps(run.get("stock", [])),
                     json.dumps(run.get("blocks", []))))
    con.close()


def last_runs(n: int = 10, path: Path | None = None) -> list[dict]:
    con = connect(path)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (n,))]
    con.close()
    for r in rows:
        r["words"] = json.loads(r["words"] or "[]")
        r["stock"] = json.loads(r.get("stock") or "[]")
        r["blocks"] = json.loads(r.get("blocks") or "[]")
    return rows


def history_before(seed: int, n: int = 10, path: Path | None = None) -> list[dict]:
    """The history a run with this seed saw: the n runs recorded before it. Lets ``--seed N`` rebuild a video exactly
    (the planner steers away from recent runs); a seed that was never recorded gets no history."""
    con = connect(path)
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT id FROM runs WHERE seed = ? ORDER BY id DESC LIMIT 1", (seed,)).fetchone()
    rows = [] if row is None else [dict(r) for r in con.execute(
        "SELECT * FROM runs WHERE id < ? ORDER BY id DESC LIMIT ?", (row["id"], n))]
    con.close()
    for r in rows:
        r["words"] = json.loads(r["words"] or "[]")
        r["stock"] = json.loads(r.get("stock") or "[]")
        r["blocks"] = json.loads(r.get("blocks") or "[]")
    return rows


def least_recently_used(files: list[Path], shas: dict[Path, str], path: Path | None = None) -> list[Path]:
    """Order music files: never-used first, then oldest last-use. Ties by file name (deterministic)."""
    con = connect(path)
    last = {sha: ts for sha, ts in con.execute("SELECT song_sha, MAX(ts) FROM runs GROUP BY song_sha")}
    con.close()
    return sorted(files, key=lambda f: (last.get(shas[f], 0.0), f.name))


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0


def violations(plan_key: dict, history: list[dict]) -> dict[str, bool]:
    """Variety gate vs the last runs. Keys ordered most → least important (relaxed in reverse order)."""
    out = {"cast_and_palette": False, "word_overlap": False, "song_and_intro": False}
    for h in history:
        if h["cast_key"] == plan_key["cast_key"] and h["palette_key"] == plan_key["palette_key"]:
            out["cast_and_palette"] = True
        if plan_key["free_words"] and jaccard(h["words"], plan_key["free_words"]) > 0.5:
            out["word_overlap"] = True                       # only for words the planner chose (not lyric-defined)
        if h["song_sha"] == plan_key["song_sha"] and h["intro_variant"] == plan_key["intro_variant"]:
            out["song_and_intro"] = True
    return out
