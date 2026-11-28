"""Pexels + Pixabay video search (spec §9/§12.2). Rules honoured:
* responses cached 24 h on disk (Pixabay requirement), polite rate limit
* <= 8 candidates per word, clips are *downloaded* (never hotlinked), few per word (no mass download)
* every source id / author / page url is kept for credits.json
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from engine import env
from engine.config import ROOT

CACHE = ROOT / "cache/stock_api"
TTL = 24 * 3600
_last_call: dict[str, float] = {}
_LOCK = threading.Lock()                 # the runtime fetcher searches from several threads
UA = {"User-Agent": "abc-engine/0.1"}


@dataclass
class Candidate:
    src: str
    id: str
    url: str            # direct mp4 url
    page: str
    author: str
    width: int
    height: int
    duration: float
    tags: str = ""
    rank: int = 0       # API relevance order
    matched: bool = False   # word found in tags / page title (set by library.pick)


def _get(src: str, url: str, params: dict, headers: dict | None = None, min_gap: float = 0.6) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    safe = {k: v for k, v in params.items() if k != "key"}           # never hash/log the key
    ck = CACHE / (hashlib.sha256(json.dumps([url, safe], sort_keys=True).encode()).hexdigest()[:20] + ".json")
    if ck.exists() and time.time() - ck.stat().st_mtime < TTL:
        return json.loads(ck.read_text("utf-8"))
    with _LOCK:                                                      # polite: one API call at a time per process
        wait = min_gap - (time.time() - _last_call.get(src, 0))
        if wait > 0:
            time.sleep(wait)
        r = requests.get(url, params=params, headers={**UA, **(headers or {})}, timeout=30)
        _last_call[src] = time.time()
    r.raise_for_status()
    data = r.json()
    ck.write_text(json.dumps(data), encoding="utf-8")
    return data


def pexels(query: str, n: int = 8) -> list[Candidate]:
    k = env.key("PEXELS_API_KEY")
    if not k:
        return []
    d = _get("pexels", "https://api.pexels.com/videos/search",
             {"query": query, "per_page": n, "orientation": "landscape", "size": "medium"},
             {"Authorization": k})
    out = []
    for i, v in enumerate(d.get("videos", [])):
        files = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4"
                 and (f.get("width") or 0) >= 1280]
        if not files:
            continue
        f = min(files, key=lambda f: (f["width"] or 0))   # smallest rendition >=1280 px: we only keep 2.6 s
        out.append(Candidate("pexels", str(v["id"]), f["link"], v.get("url", ""),
                             (v.get("user") or {}).get("name", ""), f["width"], f["height"],
                             float(v.get("duration", 0)), rank=i))
    return out


def pixabay(query: str, n: int = 8) -> list[Candidate]:
    k = env.key("PIXABAY_API_KEY")
    if not k:
        return []
    d = _get("pixabay", "https://pixabay.com/api/videos/",
             {"key": k, "q": query, "per_page": max(n, 3), "safesearch": "true",
              "video_type": "film"})
    out = []
    for i, h in enumerate(d.get("hits", [])):
        vs = h.get("videos", {})
        pick = next((vs[q] for q in ("medium", "large") if vs.get(q, {}).get("url")
                     and vs[q].get("width", 0) >= 1280 and vs[q].get("size", 0) < 90_000_000), None)
        if not pick:
            continue
        out.append(Candidate("pixabay", str(h["id"]), pick["url"], h.get("pageURL", ""),
                             h.get("user", ""), pick["width"], pick["height"],
                             float(h.get("duration", 0)), h.get("tags", ""), rank=i))
    return out


def download(c: Candidate, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with requests.get(c.url, headers=UA, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    time.sleep(0.5)
    return dest
