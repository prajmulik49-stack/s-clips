"""M0 smoke test: spinning procedural sphere, 1080p, 4x MSAA, read back every frame. Reports fps and the GL renderer.

    python tools/gl_smoke.py [--w 1920 --h 1080 --frames 240 --samples 4]
Exit code 1 (and a clear message) if OpenGL 3.3 core is unavailable. Nothing is saved except an optional PNG.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.render.gl import GL, GLUnavailableError, look_at, perspective, rotate, to_gl, translate  # noqa: E402

VS = """
#version 330
uniform mat4 mvp; uniform mat4 model;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col;
out vec3 v_n; out vec3 v_c; out vec3 v_p;
void main(){ v_n = mat3(model) * in_nrm; v_c = in_col; v_p = (model * vec4(in_pos, 1.0)).xyz;
             gl_Position = mvp * vec4(in_pos, 1.0); }
"""
FS = """
#version 330
uniform vec3 light; uniform vec3 eye;
in vec3 v_n; in vec3 v_c; in vec3 v_p; out vec4 o;
void main(){
  vec3 n = normalize(v_n); vec3 l = normalize(light);
  float wrap = clamp((dot(n, l) + 0.5) / 1.5, 0.0, 1.0);
  vec3 v = normalize(eye - v_p); vec3 h = normalize(l + v);
  float spec = pow(max(dot(n, h), 0.0), 48.0) * 0.55;
  float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.25;
  vec3 stripe = v_c * (0.75 + 0.25 * step(0.0, sin(v_p.y * 18.0)));
  o = vec4(stripe * (0.25 + 0.85 * wrap) + spec + rim, 1.0);
}
"""


def uv_sphere(seg: int = 96, rings: int = 64):
    th = np.linspace(0, np.pi, rings + 1)[:, None]
    ph = np.linspace(0, 2 * np.pi, seg + 1)[None, :]
    x, y, z = np.sin(th) * np.cos(ph), np.cos(th) * np.ones_like(ph), np.sin(th) * np.sin(ph)
    pos = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    col = np.stack([0.5 + 0.5 * x, 0.5 + 0.5 * y, 0.5 + 0.5 * z], -1).reshape(-1, 3).astype(np.float32)
    idx = []
    for r in range(rings):
        for s in range(seg):
            a, b = r * (seg + 1) + s, (r + 1) * (seg + 1) + s
            idx += [a, b, a + 1, a + 1, b, b + 1]
    return pos, pos.copy(), col, np.asarray(idx, np.uint32)


def run(w: int, h: int, frames: int, samples: int, save: Path | None = None) -> dict:
    gl = GL(w, h, samples)
    ctx = gl.ctx
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    pos, nrm, col, idx = uv_sphere()
    vbo = ctx.buffer(np.hstack([pos, nrm, col]).astype(np.float32).tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "3f 3f 3f", "in_pos", "in_nrm", "in_col")], ctx.buffer(idx.tobytes()))
    proj = perspective(35.0, w / h, 0.1, 50.0)
    view = look_at((0, 0.6, 4.5), (0, 0, 0))
    prog["light"].value = (0.5, 0.9, 0.7)
    prog["eye"].value = (0.0, 0.6, 4.5)
    # warm-up (driver shader compile) is excluded from the timing
    t_render = t_read = 0.0
    last = None
    n_timed = 0
    for f in range(frames + 5):
        model = translate(0, 0.15 * np.sin(f * 0.1), 0) @ rotate("y", f * 3.0) @ rotate("x", 18.0)
        prog["model"].write(to_gl(model))
        prog["mvp"].write(to_gl(proj @ view @ model))
        t0 = time.perf_counter()
        gl.begin((0.93, 0.95, 1.0, 1.0))
        vao.render()
        gl.end()
        t1 = time.perf_counter()
        last = gl.read_rgba()
        t2 = time.perf_counter()
        if f >= 5:
            t_render += t1 - t0
            t_read += t2 - t1
            n_timed += 1
    total = t_render + t_read
    if save is not None and last is not None:
        from PIL import Image
        Image.fromarray(np.ascontiguousarray(last[::-1, :, :3])).save(save)
    res = {"resolution": [w, h], **gl.info, "frames": n_timed,
           "fps_render_only": round(n_timed / max(t_render, 1e-9), 1),
           "fps_with_readback": round(n_timed / max(total, 1e-9), 1),
           "ms_render": round(1000 * t_render / n_timed, 2), "ms_readback": round(1000 * t_read / n_timed, 2),
           "triangles": int(len(idx) // 3)}
    gl.release()
    return res


def encode_test(w: int, h: int, frames: int, samples: int, codec: str) -> dict:
    """GL frames -> ffmpeg pipe (rgba, vflip) -> null muxer: the real production path, timed end to end."""
    import subprocess

    from engine.config import cfg, find_exe
    ffmpeg = find_exe(cfg()["paths"]["ffmpeg"]) or "ffmpeg"
    if codec == "h264_qsv":
        enc = ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "23"]
    else:
        enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    gl = GL(w, h, samples)
    ctx = gl.ctx
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    pos, nrm, col, idx = uv_sphere()
    vbo = ctx.buffer(np.hstack([pos, nrm, col]).astype(np.float32).tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "3f 3f 3f", "in_pos", "in_nrm", "in_col")], ctx.buffer(idx.tobytes()))
    proj, view = perspective(35.0, w / h, 0.1, 50.0), look_at((0, 0.6, 4.5), (0, 0, 0))
    prog["light"].value, prog["eye"].value = (0.5, 0.9, 0.7), (0.0, 0.6, 4.5)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
           "-r", "30", "-i", "-", "-vf", "vflip,format=nv12" if codec == "h264_qsv" else "vflip,format=yuv420p",
           *enc, "-f", "null", "-"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.perf_counter()
    try:
        for f in range(frames):
            model = rotate("y", f * 3.0) @ rotate("x", 18.0)
            prog["model"].write(to_gl(model))
            prog["mvp"].write(to_gl(proj @ view @ model))
            gl.begin((0.93, 0.95, 1.0, 1.0))
            vao.render()
            gl.end()
            p.stdin.write(gl.read_rgba().data)
        p.stdin.close()
        err = p.stderr.read().decode(errors="replace")
        p.wait(timeout=60)
    except (BrokenPipeError, OSError):
        err = p.stderr.read().decode(errors="replace")
    dt = time.perf_counter() - t0
    gl.release()
    return {"codec": codec, "frames": frames, "seconds": round(dt, 2), "fps_end_to_end": round(frames / dt, 1),
            "ok": p.returncode == 0, "error": err[-200:] if p.returncode else ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--save", type=str, default="")
    ap.add_argument("--encode", type=str, default="", help="also time GL -> ffmpeg (h264_qsv | libx264)")
    a = ap.parse_args()
    try:
        res = run(a.w, a.h, a.frames, a.samples, Path(a.save) if a.save else None)
    except GLUnavailableError as e:
        print(f"OPENGL 3.3 UNAVAILABLE: {e}")
        return 1
    if a.encode:
        res["encode"] = encode_test(a.w, a.h, min(a.frames, 240), a.samples, a.encode)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
