"""ffmpeg sink for rendered frames: NV12 rawvideo over a pipe, written by a background thread so rendering the next frame
overlaps with the encoder consuming the previous one (throughput = max(render, encode) instead of their sum)."""
from __future__ import annotations

import contextlib
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np

from engine.compose.render import ffmpeg_exe, pick_encoder


def encoder_args(codec: str) -> tuple[list[str], str]:
    if codec == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "22", "-look_ahead", "0"], "nv12"
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"], "yuv420p"


class FrameSink:
    def __init__(self, path: Path, width: int, height: int, fps: int = 30, codec: str | None = None,
                 audio: Path | None = None, comment: str = "", depth: int = 6, audio_ss: float = 0.0,
                 audio_t: float | None = None):
        self.codec = codec or pick_encoder()
        enc, pix = encoder_args(self.codec)
        cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "nv12",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        if audio is not None:
            if audio_ss:
                cmd += ["-ss", f"{audio_ss:.3f}"]
            if audio_t is not None:
                cmd += ["-t", f"{audio_t:.3f}"]
            cmd += ["-i", str(audio)]
        cmd += ["-vf", f"format={pix}", *enc, "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-color_range", "tv"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest"]
        if comment:
            cmd += ["-metadata", f"comment={comment}"]
        cmd += ["-movflags", "+faststart", str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.error: Exception | None = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self) -> None:
        try:
            while True:
                b = self.q.get()
                if b is None:
                    break
                self.proc.stdin.write(b)
        except (BrokenPipeError, OSError) as e:
            self.error = e

    def write(self, frame: np.ndarray) -> None:
        """Copies the frame (the renderer reuses its buffer) and queues it; blocks only when the encoder is behind."""
        if self.error:
            raise RuntimeError(f"ffmpeg pipe closed: {self.error}")
        self.q.put(frame.tobytes())

    def close(self) -> str:
        self.q.put(None)
        self.t.join()
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        self.proc.wait(timeout=300)
        if self.proc.returncode:
            raise RuntimeError(f"ffmpeg failed: {err[-400:]}")
        return err
