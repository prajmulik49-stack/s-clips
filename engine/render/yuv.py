"""GPU RGB -> NV12 (BT.709, limited range) packing, so ffmpeg receives encoder-ready frames.

One extra fullscreen pass writes an R8 texture of (W, 1.5H): rows [0, H) = Y, rows [H, 1.5H) = interleaved U,V at half
resolution (NV12). The pack texture's row 0 is the first memory row (image TOP), so ``fbo.read_into`` yields the exact
byte layout of ``-f rawvideo -pix_fmt nv12`` with no flip, no swscale and 3.1 MB per 1080p frame instead of 8.3 MB.
"""
from __future__ import annotations

import moderngl
import numpy as np

VS = """
#version 330
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""
FS = """
#version 330
uniform sampler2D u_src; uniform int u_w; uniform int u_h;
out float o;
float luma(vec3 c){ return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 fetch(int x, int yTop){ return texelFetch(u_src, ivec2(clamp(x, 0, u_w - 1), clamp(u_h - 1 - yTop, 0, u_h - 1)), 0).rgb; }
void main(){
  int x = int(gl_FragCoord.x), r = int(gl_FragCoord.y);
  if (r < u_h) {
    float y = luma(fetch(x, r));
    o = (16.0 + 219.0 * y) / 255.0;
  } else {
    int cy = r - u_h, cx = x >> 1;
    vec3 c = 0.25 * (fetch(2 * cx, 2 * cy) + fetch(2 * cx + 1, 2 * cy) + fetch(2 * cx, 2 * cy + 1) + fetch(2 * cx + 1, 2 * cy + 1));
    float y = luma(c);
    float v = ((x & 1) == 0) ? (c.b - y) / 1.8556 : (c.r - y) / 1.5748;          // U for even bytes, V for odd
    o = (128.0 + 224.0 * v) / 255.0;
  }
}
"""


class YuvPacker:
    def __init__(self, ctx: moderngl.Context, width: int, height: int):
        assert width % 2 == 0 and height % 2 == 0, "NV12 needs even dimensions"
        self.ctx, self.W, self.H = ctx, width, height
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.tex = ctx.texture((width, height * 3 // 2), 1)
        self.fbo = ctx.framebuffer([self.tex])
        self._buf = np.empty((height * 3 // 2, width), np.uint8)

    def pack(self, src: moderngl.Texture) -> np.ndarray:
        """-> (1.5H, W) uint8 NV12 bytes (valid until the next call)."""
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.W, self.H * 3 // 2)
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        src.use(0)
        self.prog["u_src"].value = 0
        self.prog["u_w"].value = self.W
        self.prog["u_h"].value = self.H
        self.vao.render(moderngl.TRIANGLES, vertices=3)
        self.fbo.read_into(self._buf, components=1, alignment=1)
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        return self._buf

    def release(self) -> None:
        self.fbo.release()
        self.tex.release()
