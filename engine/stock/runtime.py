"""Per-run stock footage: searched, downloaded and cut INSIDE the run's work folder, deleted with it.

Nothing is kept between runs: every ``abc make`` fetches its own clips (different ones every time), uses them for
the render, and the work folder (raw downloads are removed as soon as they are cut) is deleted afterwards.
Only tiny search-response JSON files are cached for 24 h (a Pixabay API rule) - never any footage.

Matching is automatic (no human review at run time): the whole word must appear in the clip's title/tags, graphics
and templates are rejected, clips with identifiable children are rejected. A run uses two different clips per word
(the song sings every word twice) and avoids the clips of the last few runs.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from engine.compose.render import ffmpeg_exe
from engine.config import sub_rng
from engine.stock import clients, library

PER_WORD = 2
TRY_AT_MOST = 8                                            # candidates downloaded per word until PER_WORD succeed
BAD = re.compile(r"\b(logo|template|green ?screen|slideshow|countdown|intro|opener|lower ?third|overlay|"
                 r"background loop|particles?|3d ?render|animation|cartoon|clipart|stock footage pack|gundam|mecha|"
                 r"robots?|anime|gameplay|game|minecraft|roblox|fortnite|vr|ai[- ]generated|midjourney|sora|nsfw|"
                 r"night|dark|silhouette|statue)\b", re.I)
# per-word subjects that match the word but are not what a child expects (found by reviewing real results)
BAD_FOR = {w: re.compile(rf"\b({pat})\b", re.I) for w, pat in {
    "quilt": "cotton|carder|carding|beating|pillow", "apple": "iphone|ipad|macbook|imac|computer|laptop|watch|phone|pie|juice",
    "jelly": "sandwich|toast|bean|beans|jellyfish|jelly fish|medusa|ocean|sea|underwater|aquarium|marine|swimming", "nose": "bleed|surgery|piercing|covid|swab", "yak": "butter|wool|tea",
    "x-ray": "cancer|tumor", "eagle": "ford|football", "lemon": "tea|juice press|cocktail", "horse": "power|horsepower",
    "car": "card|cartoon|toy|model|simulator", "guitar": "hero|tutorial"}.items()}
EXTRA_QUERY = {"x-ray": ["x-ray scan", "x ray hand"], "igloo": ["igloo snow", "igloo ice house"],
               "quilt": ["patchwork quilt", "quilt sewing"], "jelly": ["jelly dessert", "wobbly jelly"],
               "nose": ["nose close up"], "zipper": ["zipper close up"]}


HEAD_SKIP, HEAD_LEN = 1.0, 7.0          # only a 7 s slice of each clip is ever downloaded (we keep 2.6 s)


def _head(c: clients.Candidate, dest: Path) -> Path:
    """Fetch just the first few seconds of a clip: ffmpeg reads the HTTPS url with a bounded -t, so a 55 s / 15 MB video
    costs ~2 MB. Falls back to a plain download when ffmpeg can't read the url."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    skip = HEAD_SKIP if c.duration > HEAD_LEN + HEAD_SKIP + 1 else 0.0
    r = subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{skip}", "-t", f"{HEAD_LEN}",
                        "-i", c.url, "-c", "copy", "-an", str(dest)], capture_output=True, timeout=180)
    if r.returncode != 0 or not dest.exists() or dest.stat().st_size < 10_000:
        dest.unlink(missing_ok=True)
        clients.download(c, dest)
    return dest


def _retry(fn, *a, tries: int = 3, **kw):
    """Network hiccups (sleep/wake, Wi-Fi) must not cost a run its footage: retry with a growing pause."""
    for k in range(tries):
        try:
            return fn(*a, **kw)
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(3.0 * (k + 1))


def enabled() -> bool:
    return os.environ.get("ABC_STOCK", "on").lower() not in ("off", "0", "no")


def word_regex(word: str) -> re.Pattern:
    w = word.lower()
    alts = [re.escape(w)]
    if "-" in w:
        alts += [re.escape(w.replace("-", " ")), re.escape(w.replace("-", ""))]
    return re.compile(rf"(?<![a-z])(?:{'|'.join(alts)})(?:s|es)?(?![a-z])")


def relevant_text(c: clients.Candidate) -> str:
    """The words that describe the clip: Pexels -> the title slug of its page; Pixabay -> its first 6 tags (the API
    lists them by relevance), so a word buried deep in a long tag list does not count as a match."""
    slug = c.page.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").lower() if c.src == "pexels" else ""
    tags = ", ".join(t.strip() for t in (c.tags or "").lower().split(",")[:6])
    return f"{slug} {tags}".strip()


def good_candidate(c: clients.Candidate, word: str, category: str) -> bool:
    text = relevant_text(c)
    full = library._slug_text(c)
    if not word_regex(word).search(text) or BAD.search(full) or not (3.0 <= c.duration <= 120):
        return False
    if word in BAD_FOR and BAD_FOR[word].search(full):
        return False
    people = library.KID_WORDS.search(text) or (library.PEOPLE.search(text) and word.lower() not in text)
    return category == "person" or not people


class RunStock:
    """``pick()`` is what the planner calls; ``prefetch()`` fetches many words in parallel before planning."""

    def __init__(self, work_dir: Path, seed: int, avoid: set[str] | None = None, log=print, on: bool | None = None):
        self.dir = Path(work_dir) / "stock"
        self.seed, self.avoid, self.log = seed, set(avoid or ()), log
        self.on = enabled() if on is None else on
        self.ready: dict[str, list[dict]] = {}
        self.errors: dict[str, int] = {}                      # network failures per word (retried once at the end)
        self.credit: dict[str, str] = {}                      # "src:id" -> credit line (only clips actually shown)

    # ── fetching ────────────────────────────────────────────────────────────
    def fetch_word(self, word_id: str, word: str, category: str, queries: list[str]) -> list[dict]:
        if word_id in self.ready:
            return self.ready[word_id]
        self.ready[word_id] = []
        if not self.on:
            return []
        qs = list(dict.fromkeys([*library.QUERY_OVERRIDES.get(word, []), *EXTRA_QUERY.get(word, []), *queries, word]))[:3]
        cands: list[clients.Candidate] = []
        for q in qs:
            for fn in (clients.pexels, clients.pixabay):
                try:
                    cands += _retry(fn, q, 15)
                except Exception as e:  # noqa: BLE001 - one provider failing must never stop a run
                    self.errors[word_id] = self.errors.get(word_id, 0) + 1
                    self.log(f"  stock: {fn.__name__} '{q}' failed ({type(e).__name__})")
        seen, pool = set(), []
        for c in sorted(cands, key=lambda c: (c.src, c.id)):                    # deterministic order, then seeded shuffle
            if (c.src, c.id) in seen or not good_candidate(c, word, category):
                continue
            seen.add((c.src, c.id))
            pool.append(c)
        fresh = [c for c in pool if f"{c.src}:{c.id}" not in self.avoid]
        pool = fresh if len(fresh) >= PER_WORD else pool                         # tiny pools may repeat recent clips
        rng = sub_rng(self.seed, "stock", word_id)
        order = [pool[i] for i in rng.permutation(len(pool))]
        if len(order) > 2 and order[1].src == order[0].src:                       # prefer two different sites
            j = next((k for k in range(2, len(order)) if order[k].src != order[0].src), None)
            if j is not None:
                order.insert(1, order.pop(j))
        got: list[dict] = []
        for c in order[:TRY_AT_MOST]:
            if len(got) >= PER_WORD:
                break
            raw = self.dir / "raw" / f"{word_id}_{c.src}_{c.id}.mp4"
            out = self.dir / f"{word_id}_{c.src}_{c.id}.mp4"
            try:
                _retry(_head, c, raw, tries=2)
                start, _score, _dur = library.best_window(raw)
                library.cut(raw, start, out)
                if not library.bright_enough(out):
                    out.unlink(missing_ok=True)
                    self.log(f"  stock: {word} {c.src}:{c.id} skipped (too dark)")
                    continue
            except (subprocess.CalledProcessError, Exception) as e:  # noqa: BLE001
                self.errors[word_id] = self.errors.get(word_id, 0) + 1
                self.log(f"  stock: {word} {c.src}:{c.id} skipped ({type(e).__name__})")
                continue
            finally:
                raw.unlink(missing_ok=True)                                      # raw download is never kept
            key = f"{c.src}:{c.id}"
            got.append({"path": str(out), "key": key})
            self.credit[key] = f"Stock video {key} by {c.author or 'unknown'} via {c.src.capitalize()} ({c.page})"
        self.ready[word_id] = got
        return got

    def prefetch(self, items: list[tuple[str, str, str, list[str]]], workers: int = 3) -> None:
        """items = [(word_id, word, category, queries)]"""
        if not self.on or not items:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log(f"stock: downloading footage for {len(items)} words into the run folder (deleted afterwards) ...")
        done = 0
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self.fetch_word, *it) for it in items]
            for f in cf.as_completed(futs):
                f.result()
                done += 1
        for rnd, pause in enumerate((15, 30, 60), 1):          # words that failed on the network, not for lack of footage
            redo = [it for it in items if len(self.ready.get(it[0], [])) < PER_WORD and self.errors.get(it[0])]
            if not redo:
                break
            self.log(f"stock: retry round {rnd}: {len(redo)} words hit network errors, waiting {pause}s ...")
            time.sleep(pause)
            for it in redo:
                have = self.ready.pop(it[0], [])
                self.errors.pop(it[0], None)
                got = self.fetch_word(*it)
                if len(got) < len(have):                     # never end up with less than the first attempt
                    self.ready[it[0]] = have
        n = sum(len(v) for v in self.ready.values())
        missing = sorted(w for w, v in self.ready.items() if not v)
        self.log(f"stock: {n} clips ready" + (f"; no footage found for: {', '.join(missing)}" if missing else ""))

    # ── planner API ─────────────────────────────────────────────────────────
    def pick(self, word_id: str, w: dict, rng: np.random.Generator, used: set[str]) -> tuple[str | None, str, str]:
        """-> (path, credit, key). One rng draw when any clip exists. Clips shown earlier in this video are skipped
        while a fresh one is left."""
        clips = self.fetch_word(word_id, w["word"], w.get("category", ""), list(w.get("stock_queries", [])[:2]))
        if not clips:
            return None, "", ""
        fresh = [c for c in clips if c["key"] not in used] or clips
        c = fresh[int(rng.integers(0, len(fresh)))]
        used.add(c["key"])
        return c["path"], self.credit.get(c["key"], ""), c["key"]

    def credits(self, keys: list[str]) -> list[str]:
        return [self.credit[k] for k in keys if k in self.credit]
