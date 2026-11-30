"""Basic video integrity checks available at M2 (full gates: spec §11 + §13.7 land in M7)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from engine.compose.render import ffmpeg_exe
from engine.config import find_exe


def probe(video: Path) -> dict:
    exe = find_exe("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe not found")
    r = subprocess.run([exe, "-v", "error", "-show_streams", "-show_format", "-of", "json",
                        str(video)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return json.loads(r.stdout)


def loudness(video: Path) -> tuple[float, float]:
    """(integrated LUFS, true peak abs) of the audio track."""
    import pyloudnorm as pyln

    from engine.audio.sfx import SR
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(video), "-vn", "-ac", "2", "-ar",
                        str(SR), "-f", "f32le", "-"], capture_output=True)
    y = np.frombuffer(r.stdout, np.float32).reshape(-1, 2)
    meter = pyln.Meter(SR)
    return float(meter.integrated_loudness(y)), float(np.max(np.abs(y)))


def check_video(video: Path) -> dict:
    p = probe(video)
    v = next(s for s in p["streams"] if s["codec_type"] == "video")
    a = next((s for s in p["streams"] if s["codec_type"] == "audio"), None)
    fps = eval(v["r_frame_rate"])  # noqa: S307 — "30/1" from ffprobe
    vd = float(v.get("duration") or p["format"]["duration"])
    res = {"file": str(video), "resolution": [v["width"], v["height"]], "fps": fps,
           "video_s": round(vd, 3), "frames": int(v.get("nb_frames", 0)), "codec": v["codec_name"],
           "checks": {}}
    res["checks"]["fps_30"] = abs(fps - 30) < 1e-6
    if a:
        ad = float(a.get("duration") or p["format"]["duration"])
        res["audio_s"] = round(ad, 3)
        res["checks"]["av_length_within_1_frame"] = abs(ad - vd) <= 1.5 / fps
        lufs, peak = loudness(video)
        res["lufs"], res["peak"] = round(lufs, 2), round(peak, 3)
        res["checks"]["no_clipping"] = peak < 0.999
    else:
        res["checks"]["has_audio"] = False
    res["ok"] = all(res["checks"].values())
    return res
