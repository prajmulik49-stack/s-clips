"""Report what this laptop can do and pick render defaults (abc-engine v3: moderngl, no Blender in the loop).

Checks: CPU / RAM, headless OpenGL 3.3 core (GL renderer string, MSAA), a real GL smoke render + readback timing,
ffmpeg encoders (is h264_qsv *usable*, not just listed), Python packages. Writes ``machine.json``.
If OpenGL 3.3 is unavailable the script says why and exits 1 - the engine does not silently fall back.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.config import cfg, find_exe  # noqa: E402


def _run(cmd: list[str], timeout: int = 120) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def ram_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:  # noqa: BLE001
        return 0.0


def check_gl() -> dict:
    """Create a headless GL 3.3 core context and run the smoke render (tools/gl_smoke.py)."""
    out: dict = {"ok": False}
    try:
        from engine.render.gl import GLUnavailableError
        from tools.gl_smoke import run as smoke
    except Exception as e:  # noqa: BLE001
        out["error"] = f"import failed: {type(e).__name__}: {e}"
        return out
    try:
        r1080 = smoke(1920, 1080, 120, 4)
        r720 = smoke(1280, 720, 120, 4)
    except GLUnavailableError as e:
        out["error"] = str(e)
        return out
    out.update(ok=True, renderer=r1080["renderer"], version=r1080["version"], max_samples=r1080["max_samples"],
               fps_1080p_msaa4_with_readback=r1080["fps_with_readback"],
               fps_720p_msaa4_with_readback=r720["fps_with_readback"])
    return out


def check_ffmpeg(ffmpeg: str) -> dict:
    ffmpeg = find_exe(ffmpeg) or ffmpeg
    out: dict = {"found": bool(shutil.which(ffmpeg)), "path": ffmpeg}
    if not out["found"]:
        return out
    _, v = _run([ffmpeg, "-hide_banner", "-version"])
    out["version"] = v.splitlines()[0] if v else ""
    _, enc = _run([ffmpeg, "-hide_banner", "-encoders"])
    out["h264_qsv_listed"] = "h264_qsv" in enc
    out["libx264"] = "libx264" in enc
    if out["h264_qsv_listed"]:                                  # listed != usable: run a real encode
        code, log = _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                          "testsrc2=size=640x360:rate=30", "-frames:v", "10", "-c:v", "h264_qsv", "-f", "null", "-"])
        out["h264_qsv_usable"] = code == 0
        if code != 0:
            out["h264_qsv_error"] = log[-200:]
    else:
        out["h264_qsv_usable"] = False
    return out


def check_python_pkgs() -> dict:
    res = {}
    for mod in ("numpy", "cv2", "moderngl", "mapbox_earcut", "fontTools", "PIL", "yaml", "shapely", "pyclipper",
                "svgpathtools", "rapidfuzz", "imagehash", "librosa", "faster_whisper", "pyloudnorm", "typer",
                "pytest"):
        try:
            m = __import__(mod)
            res[mod] = getattr(m, "__version__", "ok")
        except Exception:  # noqa: BLE001
            res[mod] = None
    res["tesseract_binary"] = find_exe("tesseract")
    return res


def run(write: bool = True) -> dict:
    c = cfg()
    info = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": ram_gb(),
        "python": sys.version.split()[0],
        "gl": check_gl(),
        "ffmpeg": check_ffmpeg(c["paths"]["ffmpeg"]),
        "packages": check_python_pkgs(),
    }
    info["defaults"] = {"encoder": "h264_qsv" if info["ffmpeg"].get("h264_qsv_usable") else "libx264",
                        "workers": 1,                          # one GL context per process; one video at a time
                        "msaa": 4 if info["gl"].get("ok") else 0,
                        "cache_budget_gb": 1.5 if info["ram_gb"] < 10 else 2.0}
    if write:
        (ROOT / "machine.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=2))
    if not res["gl"].get("ok"):
        print("\nOpenGL 3.3 core is NOT available:", res["gl"].get("error"))
        raise SystemExit(1)
