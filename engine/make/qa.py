"""Inline QA (derived spec §16.4): gates run BEFORE cleanup; a failure keeps .work and publishes nothing."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.make.plan import MakePlan
from engine.music.analysis import MusicMap
from engine.qa.basic import loudness, probe

LUFS_TARGET, LUFS_TOL = -14.0, 1.5


def runs_longer_than(flags: np.ndarray, n: int) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j < len(flags) and flags[j]:
                j += 1
            if j - i > n:
                out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def qa_video(video: Path, plan: MakePlan, mm: MusicMap, results: list[dict], need_credits: bool = True) -> dict:
    fps = 30
    p = probe(video)
    v = next(s for s in p["streams"] if s["codec_type"] == "video")
    a = next((s for s in p["streams"] if s["codec_type"] == "audio"), None)
    vd = float(v.get("duration") or p["format"]["duration"])
    ad = float(a.get("duration") or p["format"]["duration"]) if a else 0.0
    nb = int(v.get("nb_frames") or round(vd * fps))
    hashes = [h for r in results for h in r["hashes"]]
    lum = np.array([x for r in results for x in r["lum"]])
    checks: dict[str, bool] = {}
    notes: dict = {}
    checks["duration_equals_audio_pm_1_frame"] = abs(vd - ad) <= 1.0 / fps + 0.01
    checks["frame_count_matches_plan"] = abs(nb - plan.n_frames) <= 1
    black = runs_longer_than(lum < 12, 10)
    frozen = runs_longer_than(np.array([hashes[i] == hashes[i - 1] if i else False for i in range(len(hashes))]), 10)
    checks["no_black_frames_over_10"] = not black
    checks["no_frozen_frames_over_10"] = not frozen
    notes["black_runs"], notes["frozen_runs"] = black[:5], frozen[:5]
    bad = [(n, round(mm.beatmap.on_beat_frame_error(t), 2)) for n, t in plan.beat_events
           if mm.beatmap.on_beat_frame_error(t) >= 1.0]
    checks["events_within_1_frame_of_a_beat"] = not bad
    notes["off_beat"] = bad[:8]
    lufs, peak = loudness(video)
    checks["loudness_-14_lufs_pm_1.5"] = abs(lufs - LUFS_TARGET) <= LUFS_TOL
    checks["no_clipping"] = peak < 0.999
    notes["lufs"], notes["peak"] = round(lufs, 2), round(peak, 3)
    tags = {k.lower(): str(x) for k, x in p["format"].get("tags", {}).items()}
    checks["credits_in_metadata"] = (not need_credits) or "credits" in tags.get("comment", "").lower()
    notes["video_s"], notes["audio_s"], notes["frames"] = round(vd, 3), round(ad, 3), nb
    return {"ok": all(checks.values()), "checks": checks, "notes": notes,
            "failed": [k for k, ok in checks.items() if not ok]}
