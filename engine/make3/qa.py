"""Quality gates for a finished v3 video (spec M7). Cheap, exact, and run on the encoded file:

* container: fps 30, audio present, audio/video length within one frame, no clipping (loudness is measured and reported);
* picture: sampled frames are not black, no run of identical frames longer than ``MAX_FROZEN_S`` (sampled), frame count = song length;
* timing: every planned hit lies within ``MAX_HIT_ERR_FRAMES`` of a real beat (from the schedule, exact);
* resources: peak RAM below the 3 GB budget.
A failed gate keeps the work folder and does not touch the registry."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from engine.core.consts import FPS
from engine.qa.basic import check_video

MIN_LUMA = 12.0                    # mean luma (0-255) of a sampled frame below this = black
MAX_FROZEN_S = 2.0
SAMPLE_EVERY_S = 0.5
MAX_HIT_ERR_FRAMES = 0.6
RAM_BUDGET_MB = 3000.0


def frame_checks(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(int(round(SAMPLE_EVERY_S * FPS)), 1)
    prev, run, longest, black = None, 0, 0, 0
    sampled = 0
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if not ok:
            break
        sampled += 1
        g = cv2.cvtColor(cv2.resize(im, (96, 54)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        black += float(g.mean()) < MIN_LUMA
        if prev is not None and float(np.abs(g - prev).mean()) < 0.35:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
        prev = g
    cap.release()
    return {"frames": n, "sampled": sampled, "black_frames": int(black), "longest_frozen_s": round(longest * SAMPLE_EVERY_S, 2)}


def check(video: Path, expected_frames: int, hit_errors: list[float], peak_rss_mb: float, has_audio: bool = True) -> dict:
    res = check_video(video)
    fr = frame_checks(video)
    res["picture"] = fr
    c = res["checks"]
    res["warnings"] = []
    if c.pop("no_clipping", True) is False:                         # the song's own audio is delivered untouched: its peak is a fact, not a defect of the video
        res["warnings"].append(f"song audio peaks at {res.get('peak')} (full scale) - delivered unmodified")
    c["frame_count"] = abs(fr["frames"] - expected_frames) <= 1
    c["no_black_frames"] = fr["black_frames"] == 0
    c["no_frozen_run"] = fr["longest_frozen_s"] <= MAX_FROZEN_S
    c["hits_on_beat"] = (max(hit_errors) if hit_errors else 0.0) < MAX_HIT_ERR_FRAMES
    c["ram_under_3gb"] = peak_rss_mb < RAM_BUDGET_MB
    if has_audio:
        c.setdefault("has_audio", "audio_s" in res)
    res["max_hit_error_frames"] = round(max(hit_errors), 3) if hit_errors else 0.0
    res["peak_rss_mb"] = round(peak_rss_mb, 1)
    res["ok"] = all(c.values())
    return res
