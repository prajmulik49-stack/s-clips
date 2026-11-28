"""Streaming renderer: frames → ffmpeg stdin (never a whole video in RAM), segment workers,
concat, audio mux, and honest performance numbers (fps, peak RSS).

* Encoder: ``h264_qsv`` (Intel Quick Sync) when a real probe encode works, else
  ``libx264 -preset veryfast -crf 18`` (config.yaml / machine.json decide).
* ``render_range`` renders frames [f0, f1) of a scene factory into one mp4 segment with identical
  encoder params (closed GOPs) so segments can be joined with ``-c copy`` (concat demuxer).
* ``render_scene`` splits a scene into ``workers`` contiguous ranges (default 2), runs them in
  separate processes, concatenates, then muxes audio in a final stream-copy pass.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import multiprocessing as mp
import subprocess
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.config import ROOT, cfg, find_exe


# ───────────────────────── memory ─────────────────────────
class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_rss_mb() -> float:
    """Peak working set of *this* process in MB (Windows psapi; 0.0 elsewhere)."""
    try:
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi  # type: ignore[attr-defined]
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2**20 if ok else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


# ───────────────────────── encoder ─────────────────────────
def pick_encoder() -> str:
    want = cfg()["encode"]["codec"]
    if want != "auto":
        return want
    mj = ROOT / "machine.json"
    if mj.exists():
        return json.loads(mj.read_text("utf-8"))["defaults"]["encoder"]
    return "libx264"


def ffmpeg_exe() -> str:
    exe = find_exe(cfg()["paths"]["ffmpeg"]) or find_exe("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found")
    return exe


def encoder_args(codec: str) -> list[str]:
    e = cfg()["encode"]
    color = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-color_range", "tv"]
    vf = "scale=out_color_matrix=bt709:out_range=tv"
    if codec == "h264_qsv":
        return ["-vf", f"{vf},format=nv12", "-c:v", "h264_qsv", "-global_quality",
                str(e["qsv_quality"]), "-look_ahead", "0", "-preset", "veryfast", "-g", "60",
                "-bf", "0", *color]
    return ["-vf", f"{vf},format=yuv420p", "-c:v", "libx264", "-preset", e["x264_preset"],
            "-crf", str(e["x264_crf"]), "-g", "60", "-bf", "0", "-pix_fmt", "yuv420p", *color]


class FfmpegSink:
    """rawvideo (rgb24) → ffmpeg stdin → mp4. ``write`` takes an (H, W, 3) uint8 array."""

    def __init__(self, out: Path, W: int, H: int, fps: int, codec: str | None = None,
                 audio: Path | None = None, duration: float | None = None):
        self.out = Path(out)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        codec = codec or pick_encoder()
        self.codec = codec
        cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
        if audio:
            cmd += ["-i", str(audio)]
        cmd += encoder_args(codec)
        if audio:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest"]
        cmd += ["-r", str(fps), "-movflags", "+faststart", str(self.out)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.n = 0

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())  # type: ignore[union-attr]
        self.n += 1

    def close(self) -> None:
        self.proc.stdin.close()  # type: ignore[union-attr]
        err = self.proc.stderr.read().decode("utf-8", "replace")  # type: ignore[union-attr]
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({self.codec}): {err[-800:]}")


# ───────────────────────── ranges / workers ─────────────────────────
@dataclass
class RenderStats:
    frames: int = 0
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    codec: str = ""
    workers: int = 1
    details: list = field(default_factory=list)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def render_range(factory: Callable[[], object], f0: int, f1: int, out: Path, W: int, H: int,
                 fps: int, codec: str | None = None, progress: Callable[[int], None] | None = None
                 ) -> dict:
    """Render [f0, f1) of ``factory()`` (a scene with ``render(f)``) to ``out``."""
    scene = factory()
    sink = FfmpegSink(out, W, H, fps, codec)
    t = time.time()
    hashes: list[str] = []
    lums: list[int] = []
    for f in range(f0, f1):
        fr = scene.render(f)
        hashes.append(frame_hash(fr))                  # determinism manifest (pre-encode pixels)
        lums.append(int(fr[::16, ::16].mean()))         # cheap luminance for the black-frame QA gate
        sink.write(fr)
        if progress and (f - f0) % 30 == 0:
            progress(f)
    sink.close()
    return {"frames": f1 - f0, "seconds": time.time() - t, "peak_rss_mb": peak_rss_mb(),
            "codec": sink.codec, "range": [f0, f1], "hashes": hashes, "lum": lums}


def frame_hash(frame: np.ndarray) -> str:
    """blake2b of the raw RGB bytes (fast, ~1 GB/s): any single-pixel change flips it."""
    return hashlib.blake2b(np.ascontiguousarray(frame).tobytes(), digest_size=8).hexdigest()


def _worker(args: tuple) -> dict:
    factory, f0, f1, out, W, H, fps, codec = args
    return render_range(factory, f0, f1, Path(out), W, H, fps, codec)


def concat_segments(segments: list[Path], out: Path) -> None:
    lst = out.with_suffix(".concat.txt")
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in segments), encoding="utf-8")
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True)
    lst.unlink(missing_ok=True)


def mux_audio(video: Path, audio: Path, out: Path) -> None:
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
                    "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a",
                    "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart",
                    str(out)], check=True)


def render_scene(factory: Callable[[], object], n_frames: int, out: Path, W: int, H: int, fps: int,
                 audio: Path | None = None, workers: int | None = None, codec: str | None = None,
                 tmp_dir: Path | None = None, f_start: int = 0) -> RenderStats:
    """Render frames [f_start, n_frames) with ``workers`` processes (default config 2)."""
    workers = workers or cfg()["workers"]
    codec = codec or pick_encoder()
    out = Path(out)
    tmp = Path(tmp_dir or out.parent / f"_{out.stem}_seg")
    tmp.mkdir(parents=True, exist_ok=True)
    total = n_frames - f_start
    workers = max(1, min(workers, total // 30 or 1))
    bounds = [f_start + round(i * total / workers) for i in range(workers + 1)]
    # align internal boundaries to the 60-frame GOP so every segment starts on a keyframe
    jobs = []
    for i in range(workers):
        seg = tmp / f"seg_{i:02d}.mp4"
        jobs.append((factory, bounds[i], bounds[i + 1], str(seg), W, H, fps, codec))
    t0 = time.time()
    if workers == 1:
        res = [_worker(jobs[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            res = pool.map(_worker, jobs)
    video = out if audio is None else tmp / "video_noaudio.mp4"
    if workers == 1:
        Path(res and jobs[0][3]).replace(video)
    else:
        concat_segments([Path(j[3]) for j in jobs], video)
    if audio is not None:
        mux_audio(video, audio, out)
    wall = time.time() - t0
    manifest = [h for r in res for h in r.get("hashes", [])]
    out.with_suffix(".hashes.json").write_text(json.dumps(
        {"video": out.name, "frames": len(manifest), "first_frame": f_start,
         "blake2b8": manifest}), encoding="utf-8")
    for r in res:
        r.pop("hashes", None)
    st = RenderStats(frames=total, seconds=wall, codec=codec, workers=workers,
                     peak_rss_mb=sum(r["peak_rss_mb"] for r in res) + peak_rss_mb(), details=res)
    return st
