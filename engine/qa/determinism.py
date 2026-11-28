"""Determinism verification (prompt hard constraint: same manifest + same assets = identical frames).

verify_scene checks, on freshly built scenes:
  1. sequential rendering == shuffled rendering (eye physics is re-simulated on random access)
  2. two independently constructed scenes agree (no hidden global/time/hash state)
  3. OpenCV single-thread == multi-thread (thread count must not change pixels)
  4. the pre-encode frame hashes of an earlier render (``*.hashes.json``) still match
  5. audio: SFX synthesis + mix are bit-identical across runs
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from engine.compose.render import frame_hash


def sample_frames(n: int, k: int = 12) -> list[int]:
    """Evenly spread, always including the first and last frame (no RNG)."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def verify_scene(factory, n_frames: int, k: int = 12, manifest: Path | None = None) -> dict:
    frames = sample_frames(n_frames, k)
    res: dict = {"frames_checked": frames, "checks": {}}
    a, b = factory(), factory()
    seq = {f: frame_hash(a.render(f)) for f in range(0, max(frames) + 1) if f in frames}
    shuf = {f: frame_hash(b.render(f)) for f in reversed(frames)}
    res["checks"]["sequential_equals_shuffled"] = seq == shuf
    c = factory()
    res["checks"]["independent_scenes_equal"] = {f: frame_hash(c.render(f)) for f in frames} == seq
    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    d = factory()
    one = {f: frame_hash(d.render(f)) for f in frames}
    cv2.setNumThreads(prev)
    res["checks"]["cv2_threads_1_equals_n"] = one == seq
    if manifest and manifest.exists():
        m = json.loads(manifest.read_text("utf-8"))
        base = m.get("first_frame", 0)
        res["checks"]["matches_previous_render_manifest"] = all(
            m["blake2b8"][f - base] == seq[f] for f in frames if 0 <= f - base < len(m["blake2b8"]))
    res["ok"] = all(res["checks"].values())
    return res


def audio_hash(y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y, dtype=np.float32).tobytes()).hexdigest()[:16]


def verify_audio(build) -> dict:
    """``build()`` returns the mixed float32 array; run twice and compare bit-for-bit."""
    h1, h2 = audio_hash(build()), audio_hash(build())
    return {"hash": h1, "ok": h1 == h2}
