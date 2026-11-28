"""Curated local stock library (spec §9, M5): search -> filter -> download few -> best motion window
-> pre-cut 1080p/30fps -> catalog + credits.json. Deterministic given the cached API responses
(ties broken by id; no randomness). Live API results change, so renders only ever read the local,
approved clips recorded in catalog/words.yaml."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from engine.compose.render import ffmpeg_exe
from engine.config import ROOT
from engine.stock import clients
from engine.stock.clients import Candidate

CUT_S = 2.6               # one bar ≈ 2.09 s + wipe/Ken-Burns margin
KID_WORDS = re.compile(r"\b(child|children|kid|kids|baby|toddler|girl|boy|infant|teen|student|pupil)\b", re.I)
PEOPLE = re.compile(r"\b(woman|man|people|person|family|couple|face|portrait)\b", re.I)
QUERY_OVERRIDES = {
    "igloo": ["igloo snow", "igloo ice house"], "jelly": ["jelly dessert", "fruit jelly"],
    "quilt": ["patchwork quilt", "quilt fabric"], "x-ray": ["x-ray scan", "x-ray machine"],
    "yak": ["yak animal", "yak mountain"], "zipper": ["zipper close up", "zip fastener"],
    "car": ["red car driving", "car road"], "rocket": ["rocket launch", "space rocket"],
    "eagle": ["eagle flying", "bald eagle"], "snake": ["snake slithering", "snake close up"],
    "turtle": ["sea turtle swimming", "turtle"], "volcano": ["volcano eruption", "volcano lava"],
    "apple": ["apples fruit", "red apple"], "guitar": ["playing guitar close up", "guitar strings"],
    "horse": ["horse running", "horse field"], "parrot": ["parrot macaw", "colorful parrot"],
    "unicorn": ["unicorn toy", "unicorn"], "nose": ["nose close up", "smelling nose"],
    "motorcycle": ["motorcycle riding", "motorbike"], "lemon": ["lemons", "lemon slice"],
}


def _slug_text(c: Candidate) -> str:
    return f"{c.tags} {c.page}".lower()


def pick(word: str, category: str, cands: list[Candidate], k: int) -> list[Candidate]:
    seen, out = set(), []
    w = word.lower().replace("-", " ")
    scored = []
    for c in cands:
        if (c.src, c.id) in seen or not (3.0 <= c.duration <= 90):
            continue
        seen.add((c.src, c.id))
        text = _slug_text(c)
        if category != "person" and (KID_WORDS.search(text) or (PEOPLE.search(text) and w not in text)):
            continue                                   # kids content: avoid identifiable people
        c.matched = w in text or w.replace(" ", "-") in text or w.rstrip("s") in text
        bonus = (3.0 if c.matched else 0.0) - 0.15 * c.rank
        scored.append((bonus, c))
    scored.sort(key=lambda t: (-t[0], t[1].src, t[1].id))  # deterministic order
    matched = [c for _, c in scored if c.matched]
    for src in ("pexels", "pixabay"):                      # at most one per source first
        for c in matched:
            if c.src == src and len(out) < k:
                out.append(c)
                break
    for c in matched:
        if c not in out and len(out) < k:
            out.append(c)
    if not out and scored:                                 # nothing matched: best-ranked, UNAPPROVED
        out.append(scored[0][1])
    return out


def best_window(path: Path, win_s: float = CUT_S, fps_s: float = 5.0,
                max_s: float = 30.0) -> tuple[float, float, float]:
    """Return (start_s, motion_score, duration_s): highest-motion window with no scene cut."""
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / vfps
    n = min(n, int(max_s * vfps))                       # only the first max_s seconds are analysed
    step = max(int(round(vfps / fps_s)), 1)
    prev, motion, lap = None, [], []
    for i in range(n):                                  # sequential read: seeking each sample was ~10x slower
        if not cap.grab():
            break
        if i % step:
            continue
        ok, im = cap.retrieve()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(im, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap.append(cv2.Laplacian(g, cv2.CV_32F).var())
        motion.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    m = np.array(motion[1:]) if len(motion) > 1 else np.array([0.0])
    w = int(round(win_s * fps_s))
    if len(m) <= w:
        return 0.0, float(m.mean()), dur
    med = float(np.median(m)) + 1e-3
    best, best_s = -1.0, 0.0
    for s in range(0, len(m) - w + 1):
        seg = m[s:s + w]
        if seg.max() > 6 * med + 12:                   # a hard cut inside the window
            continue
        sc = float(seg.mean()) * (1.0 if lap[s] > 30 else 0.6)   # prefer sharp footage
        if sc > best:
            best, best_s = sc, (s + 1) / fps_s
    return (best_s, max(best, 0.0), dur) if best >= 0 else (0.0, float(m.mean()), dur)


def bright_enough(path: Path, min_median: float = 55.0, min_floor: float = 30.0) -> bool:
    """False for dark / fading-to-black footage: the median luminance of the clip must be >= min_median and no
    sampled frame may fall below min_floor (a black frame inside a block would trip the black-frame QA)."""
    cap = cv2.VideoCapture(str(path))
    vals = []
    i = 0
    while cap.grab():
        if i % 6 == 0:
            ok, im = cap.retrieve()
            if ok:
                vals.append(float(cv2.cvtColor(im[::8, ::8], cv2.COLOR_BGR2GRAY).mean()))
        i += 1
    cap.release()
    return bool(vals) and float(np.median(vals)) >= min_median and min(vals) >= min_floor


def cut(src: Path, start: float, out: Path, win_s: float = CUT_S) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}",
                    "-t", f"{win_s:.3f}", "-i", str(src), "-vf",
                    "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,fps=30",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-g", "30", str(out)], check=True)
    return out


def build_word(word_id: str, k: int = 2, log=print) -> list[dict]:
    wp = ROOT / "catalog/words.yaml"
    data = yaml.safe_load(wp.read_text("utf-8"))
    w = next(x for x in data["words"] if x["id"] == word_id)
    qs = QUERY_OVERRIDES.get(w["word"], w["stock_queries"])[:2]
    cands: list[Candidate] = []
    for q in qs:
        for fn in (clients.pexels, clients.pixabay):
            try:
                cands += fn(q, 8)
            except Exception as e:  # noqa: BLE001 - one provider failing must not stop the build
                log(f"  ! {fn.__name__} '{q}': {type(e).__name__}")
    chosen = pick(w["word"], w["category"], cands, k)
    log(f"[stock] {word_id}: {len(cands)} candidates -> {len(chosen)} chosen")
    clips = []
    for c in chosen:
        raw = ROOT / "assets/stock" / word_id / "raw" / f"{c.src}_{c.id}.mp4"
        try:
            clients.download(c, raw)
            start, score, dur = best_window(raw)
            cutp = ROOT / "assets/stock" / word_id / f"{c.src}_{c.id}_cut.mp4"
            for attempt in range(3):          # transient ffmpeg failures under heavy load
                try:
                    cut(raw, start if attempt < 2 else 0.0, cutp)
                    break
                except subprocess.CalledProcessError:
                    if attempt == 2:
                        raise
        except Exception as e:  # noqa: BLE001
            log(f"  ! {c.src}:{c.id} failed: {type(e).__name__}: {e}")
            continue
        clips.append({"path": str(cutp.relative_to(ROOT)).replace("\\", "/"), "src": c.src,
                      "id": c.id, "start": round(start, 2), "score": round(score, 3),
                      "approved": bool(c.matched), "author": c.author, "page_url": c.page,
                      "duration": round(dur, 1), "review": "auto"})
        log(f"  {c.src}:{c.id} start {start:.1f}s motion {score:.2f} by {c.author}")
    if clips:
        old = {c["id"]: c for c in w.get("stock_clips", []) if c.get("review") == "human"}
        w["stock_clips"] = [*old.values(), *[c for c in clips if c["id"] not in old]]
        wp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100),
                      encoding="utf-8")
        write_credits(data)
    return clips


def write_credits(data: dict | None = None) -> Path:
    data = data or yaml.safe_load((ROOT / "catalog/words.yaml").read_text("utf-8"))
    credits = {}
    for w in data["words"]:
        cl = [c for c in w.get("stock_clips", []) if c.get("approved")]
        if cl:
            credits[w["id"]] = [{k: c[k] for k in ("src", "id", "author", "page_url")} for c in cl]
    p = ROOT / "assets/stock/credits.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(credits, indent=1, ensure_ascii=False), encoding="utf-8")
    return p
