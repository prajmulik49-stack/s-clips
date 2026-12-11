"""Headless OpenGL 3.3 core context + an MSAA framebuffer that resolves to a texture and reads back to numpy.

One context per process (spec v3 §4). ``GL.begin()`` -> draw -> ``GL.end()`` -> ``GL.read()``.
"""
from __future__ import annotations

import numpy as np

try:
    import moderngl
except ImportError as e:  # pragma: no cover - environment problem, reported by tools/check_machine.py
    raise RuntimeError("moderngl is not installed (pip install moderngl)") from e


class GLUnavailableError(RuntimeError):
    """OpenGL 3.3 core could not be created on this machine."""


def make_context() -> moderngl.Context:
    try:
        import os
        backend = os.environ.get("ABC_GL_BACKEND")          # "egl" on a headless Linux server (Mesa llvmpipe)
        if backend:
            return moderngl.create_standalone_context(require=330, backend=backend)
        return moderngl.create_standalone_context(require=330)
    except Exception as e:  # noqa: BLE001
        raise GLUnavailableError(f"cannot create a headless OpenGL 3.3 core context: {e}") from e


class GL:
    """Render target: 4x MSAA colour+depth renderbuffers -> resolved RGBA texture (also usable as a texture)."""

    def __init__(self, width: int, height: int, samples: int = 4, ctx: moderngl.Context | None = None):
        self.ctx = ctx or make_context()
        self.W, self.H, self.samples = width, height, samples
        c = self.ctx
        self.samples = min(samples, int(c.info.get("GL_MAX_SAMPLES", samples)))
        self._color_ms = c.renderbuffer((width, height), 4, samples=self.samples)
        self._depth_ms = c.depth_renderbuffer((width, height), samples=self.samples)
        self.fbo_ms = c.framebuffer([self._color_ms], self._depth_ms)
        self.tex = c.texture((width, height), 4)
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo = c.framebuffer([self.tex])

    @property
    def info(self) -> dict:
        i = self.ctx.info
        return {"renderer": i.get("GL_RENDERER"), "vendor": i.get("GL_VENDOR"), "version": i.get("GL_VERSION"),
                "max_samples": i.get("GL_MAX_SAMPLES"), "samples_used": self.samples,
                "max_texture_size": i.get("GL_MAX_TEXTURE_SIZE")}

    def begin(self, clear: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)) -> None:
        self.fbo_ms.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.fbo_ms.clear(*clear, depth=1.0)

    def end(self) -> None:
        """Resolve MSAA into ``self.fbo`` / ``self.tex``."""
        self.ctx.copy_framebuffer(self.fbo, self.fbo_ms)

    def read_rgba(self) -> np.ndarray:
        """Resolved frame, (H, W, 4) uint8, **bottom row first** (OpenGL order), into a reused buffer (valid until the
        next call). Fastest path on this iGPU (~5 ms @1080p); feed ffmpeg ``-pix_fmt rgba -vf vflip``."""
        if getattr(self, "_out", None) is None:
            self._out = np.empty((self.H, self.W, 4), np.uint8)
        self.fbo.read_into(self._out, components=4, alignment=1)
        return self._out

    def read(self, components: int = 3) -> np.ndarray:
        """Resolved frame as a fresh (H, W, components) uint8 array in image order (top row first). Slower; for
        contact sheets and tests."""
        return np.ascontiguousarray(self.read_rgba()[::-1, :, :components])

    def release(self) -> None:
        for o in (self.fbo, self.tex, self.fbo_ms, self._color_ms, self._depth_ms):
            o.release()


# ───────────────────────── matrices ─────────────────────────
def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), np.float32)
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye, target, up = (np.asarray(v, np.float32) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = (x, y, z)
    return m


def scale(x: float, y: float | None = None, z: float | None = None) -> np.ndarray:
    return np.diag([x, x if y is None else y, x if z is None else z, 1.0]).astype(np.float32)


def rotate(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4, dtype=np.float32)
    if axis == "x":
        m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    elif axis == "y":
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def to_gl(m: np.ndarray) -> bytes:
    """Row-major numpy matrix -> column-major bytes for a mat4 uniform."""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()
