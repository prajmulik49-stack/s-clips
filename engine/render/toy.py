"""Toy shading + stage rendering on top of ``engine.render.gl``.

* ``ToyRenderer.draw(mesh, model, material)``: wrapped diffuse + hemispheric ambient + soft specular + fresnel rim,
  vertex colours x tint, procedural patterns (gradient, stripes, dots, speckle, rainbow) computed from object space.
* ``draw_sky`` (gradient + glow), ``draw_floor`` (tinted glossy floor over a planar mirror reflection), contact shadows.
Everything is generated per frame in shaders / numpy - nothing is loaded from disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.geom.material import PATTERNS, Material
from engine.geom.mesh import Mesh
from engine.render.gl import GL, to_gl

try:
    import moderngl
except ImportError as e:  # pragma: no cover
    raise RuntimeError("moderngl is not installed") from e


TOY_VS = """
#version 330
uniform mat4 u_mvp; uniform mat4 u_model;
in vec3 in_pos; in vec3 in_nrm; in vec4 in_col;
out vec3 v_n; out vec4 v_c; out vec3 v_w; out vec3 v_o;
void main(){
  vec4 w = u_model * vec4(in_pos, 1.0);
  v_w = w.xyz; v_o = in_pos; v_c = in_col;
  v_n = mat3(transpose(inverse(u_model))) * in_nrm;
  gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

TOY_FS = """
#version 330
uniform vec3 u_eye; uniform vec3 u_key_dir; uniform vec3 u_key_col; uniform vec3 u_fill_col;
uniform vec3 u_sky; uniform vec3 u_ground;
uniform vec3 u_tint; uniform vec3 u_col2; uniform int u_pattern; uniform float u_pscale; uniform float u_pphase;
uniform float u_spec; uniform float u_shin; uniform vec3 u_rim_col; uniform float u_rim; uniform float u_emit;
uniform float u_reflect; uniform float u_floor_y; uniform vec3 u_floor_col; uniform float u_fade;
in vec3 v_n; in vec4 v_c; in vec3 v_w; in vec3 v_o; out vec4 o;

float hash(vec3 p){ p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
vec3 hue(float h){ return clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0); }

void main(){
  vec3 n = normalize(v_n);
  if (!gl_FrontFacing) n = -n;
  vec3 albedo = v_c.rgb * u_tint;
  float t = v_o.y * u_pscale + u_pphase;
  if (u_pattern == 1)      albedo = mix(albedo, u_col2, smoothstep(0.0, 1.0, t));
  else if (u_pattern == 2) albedo = mix(albedo, u_col2, step(0.5, fract(t)));
  else if (u_pattern == 3) { vec3 q = v_o * u_pscale * 2.0; vec3 c = floor(q); vec3 l = fract(q) - 0.5;
                             float on = step(0.55, hash(c)); albedo = mix(albedo, u_col2, on * (1.0 - smoothstep(0.22, 0.30, length(l)))); }
  else if (u_pattern == 4) albedo = mix(albedo, u_col2, step(0.965, hash(floor(v_o * u_pscale * 9.0))));
  else if (u_pattern == 5) albedo = mix(albedo, hue(fract(t * 0.5)) * 0.9 + 0.1, 0.85);
  else if (u_pattern == 6) { vec3 q = floor(v_o * u_pscale * 2.0); albedo = mix(albedo, u_col2, mod(q.x + q.y + q.z, 2.0)); }
  vec3 L = normalize(u_key_dir);
  float wrap = clamp((dot(n, L) + 0.45) / 1.45, 0.0, 1.0);
  float fillw = clamp(dot(n, normalize(vec3(-L.x, 0.2, L.z * 0.5 + 0.5))) * 0.5 + 0.5, 0.0, 1.0);
  vec3 amb = mix(u_ground, u_sky, n.y * 0.5 + 0.5);
  vec3 col = albedo * (amb + u_key_col * wrap + u_fill_col * fillw * 0.45);
  vec3 V = normalize(u_eye - v_w);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(n, H), 0.0), u_shin) * u_spec * (0.35 + 0.65 * wrap);
  float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0) * u_rim;
  col += spec + u_rim_col * rim + albedo * u_emit;
  float a = 1.0;
  if (u_reflect > 0.5) {                                   // mirrored copy: fade towards the floor tint with height
    float hgt = abs(v_w.y - u_floor_y);
    col = mix(col, u_floor_col, clamp(hgt * u_fade, 0.0, 0.92));
  }
  o = vec4(col, a);
}
"""

SKY_VS = """
#version 330
out vec2 v_uv;
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); v_uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.9999, 1.0); }
"""
SKY_FS = """
#version 330
uniform vec3 u_top; uniform vec3 u_mid; uniform vec3 u_bot; uniform float u_horizon; uniform vec2 u_glow; uniform vec3 u_glow_col;
uniform vec2 u_aspect;
in vec2 v_uv; out vec4 o;
float h2(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
void main(){
  float y = v_uv.y;
  vec3 c = y > u_horizon ? mix(u_mid, u_top, smoothstep(u_horizon, 1.0, y)) : mix(u_bot, u_mid, smoothstep(0.0, u_horizon, y));
  float g = exp(-pow(length((v_uv - u_glow) * u_aspect) * 2.2, 2.0));
  c += u_glow_col * g * 0.35;
  vec2 d = (v_uv - 0.5) * u_aspect;
  c *= 1.0 - 0.18 * dot(d, d);                              // vignette
  c += (h2(gl_FragCoord.xy) - 0.5) / 255.0;                 // dither: no banding in gradients
  o = vec4(c, 1.0);
}
"""

FLOOR_VS = """
#version 330
uniform mat4 u_vp; in vec3 in_pos; out vec3 v_w;
void main(){ v_w = in_pos; gl_Position = u_vp * vec4(in_pos, 1.0); }
"""
FLOOR_FS = """
#version 330
uniform vec3 u_eye; uniform vec3 u_col; uniform vec3 u_col2; uniform int u_kind; uniform float u_scale;
uniform float u_refl; uniform vec3 u_haze; uniform vec4 u_shadow[8]; uniform int u_nshadow;
in vec3 v_w; out vec4 o;
void main(){
  vec3 c = u_col;
  vec2 q = v_w.xz * u_scale;
  if (u_kind == 1) c = mix(u_col, u_col2, mod(floor(q.x) + floor(q.y), 2.0));
  else if (u_kind == 2) c = mix(u_col, u_col2, step(0.5, fract(q.x)));
  float dist = length(v_w - u_eye);
  vec3 V = normalize(u_eye - v_w);
  float fres = pow(1.0 - clamp(V.y, 0.0, 1.0), 3.0);
  float refl = clamp(u_refl + fres * (1.0 - u_refl), 0.0, 1.0);
  float shade = 1.0;
  for (int i = 0; i < 8; i++) { if (i >= u_nshadow) break;                    // soft contact shadows (x, z, radius, strength)
    float d = length((v_w.xz - u_shadow[i].xy) / u_shadow[i].z);
    shade *= 1.0 - u_shadow[i].w * exp(-d * d * 1.6); }
  c = mix(c, u_haze, clamp(dist * 0.012, 0.0, 0.5));
  o = vec4(c * shade, 1.0 - refl);
}
"""


@dataclass
class Lights:
    key_dir: tuple[float, float, float] = (0.5, 0.9, 0.7)
    key_col: tuple[float, float, float] = (0.78, 0.74, 0.70)
    fill_col: tuple[float, float, float] = (0.40, 0.46, 0.55)
    sky: tuple[float, float, float] = (0.46, 0.50, 0.58)
    ground: tuple[float, float, float] = (0.30, 0.28, 0.30)


@dataclass
class GPUMesh:
    vao: moderngl.VertexArray
    vbo: moderngl.Buffer
    ibo: moderngl.Buffer
    n: int
    _own: list = field(default_factory=list)

    def release(self) -> None:
        for o in (self.vao, self.vbo, self.ibo):
            o.release()


class ToyRenderer:
    def __init__(self, gl: GL):
        self.gl = gl
        ctx = gl.ctx
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=TOY_VS, fragment_shader=TOY_FS)
        self.sky = ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.floor = ctx.program(vertex_shader=FLOOR_VS, fragment_shader=FLOOR_FS)
        self._sky_vao = ctx.vertex_array(self.sky, [])
        quad = np.array([[-60, 0, -60], [60, 0, -60], [60, 0, 60], [-60, 0, -60], [60, 0, 60], [-60, 0, 60]], np.float32)
        self._floor_vbo = ctx.buffer(quad.tobytes())
        self._floor_vao = ctx.vertex_array(self.floor, [(self._floor_vbo, "3f", "in_pos")])
        self.view = np.eye(4, dtype=np.float32)
        self.proj = np.eye(4, dtype=np.float32)
        self.eye = np.zeros(3, np.float32)
        self.lights = Lights()
        self.floor_y = 0.0
        self.floor_col = (0.80, 0.82, 0.88)
        self._set_lights()

    # ── setup ───────────────────────────────────────────────────────────────
    def upload(self, mesh: Mesh) -> GPUMesh:
        mesh.with_normals()
        data = np.hstack([mesh.pos, mesh.nrm, mesh.colors()]).astype(np.float32)
        vbo = self.ctx.buffer(data.tobytes())
        ibo = self.ctx.buffer(mesh.idx.astype(np.uint32).tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 4f", "in_pos", "in_nrm", "in_col")], ibo)
        return GPUMesh(vao, vbo, ibo, int(mesh.idx.size))

    def set_camera(self, view: np.ndarray, proj: np.ndarray, eye) -> None:
        self.view, self.proj, self.eye = view, proj, np.asarray(eye, np.float32)

    def set_lights(self, lights: Lights) -> None:
        self.lights = lights
        self._set_lights()

    def _set_lights(self) -> None:
        p, L = self.prog, self.lights
        for name, v in (("u_key_dir", L.key_dir), ("u_key_col", L.key_col), ("u_fill_col", L.fill_col),
                        ("u_sky", L.sky), ("u_ground", L.ground)):
            if name in p:
                p[name].value = tuple(float(x) for x in v)

    # ── drawing ─────────────────────────────────────────────────────────────
    def _apply_material(self, m: Material) -> None:
        p = self.prog
        p["u_tint"].value = m.tint
        p["u_col2"].value = m.col2
        p["u_pattern"].value = PATTERNS[m.pattern]
        p["u_pscale"].value = m.pscale
        p["u_pphase"].value = m.pphase
        p["u_spec"].value = m.spec
        p["u_shin"].value = m.shin
        p["u_rim_col"].value = m.rim_col
        p["u_rim"].value = m.rim
        p["u_emit"].value = m.emit

    def draw(self, gm: GPUMesh, model: np.ndarray, mat: Material, reflect: bool = False) -> None:
        p = self.prog
        mvp = self.proj @ self.view @ model
        p["u_mvp"].write(to_gl(mvp))
        p["u_model"].write(to_gl(model))
        p["u_eye"].value = tuple(float(x) for x in self.eye)
        p["u_reflect"].value = 1.0 if reflect else 0.0
        p["u_floor_y"].value = self.floor_y
        p["u_floor_col"].value = self.floor_col
        p["u_fade"].value = 0.9
        self._apply_material(mat)
        self.ctx.front_face = "cw" if reflect else "ccw"
        gm.vao.render()
        self.ctx.front_face = "ccw"

    def draw_sky(self, top, mid, bot, horizon: float = 0.42, glow=(0.5, 0.75), glow_col=(1.0, 0.95, 0.85)) -> None:
        self.ctx.disable(moderngl.DEPTH_TEST)
        s = self.sky
        s["u_top"].value, s["u_mid"].value, s["u_bot"].value = (tuple(map(float, c)) for c in (top, mid, bot))
        s["u_horizon"].value = horizon
        s["u_glow"].value = glow
        s["u_glow_col"].value = tuple(map(float, glow_col))
        s["u_aspect"].value = (self.gl.W / self.gl.H, 1.0)
        self._sky_vao.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def draw_floor(self, col, col2=None, kind: str = "plain", scale: float = 1.0, reflectivity: float = 0.55,
                   haze=(0.85, 0.88, 0.95), shadows: list[tuple[float, float, float, float]] | None = None) -> None:
        f = self.floor
        f["u_vp"].write(to_gl(self.proj @ self.view))
        f["u_eye"].value = tuple(float(x) for x in self.eye)
        f["u_col"].value = tuple(map(float, col))
        f["u_col2"].value = tuple(map(float, col2 if col2 is not None else col))
        f["u_kind"].value = {"plain": 0, "checker": 1, "stripes": 2}[kind]
        f["u_scale"].value = scale
        f["u_refl"].value = reflectivity
        f["u_haze"].value = tuple(map(float, haze))
        sh = (shadows or [])[:8]
        arr = np.zeros((8, 4), np.float32)
        for i, s in enumerate(sh):
            arr[i] = s
        f["u_nshadow"].value = len(sh)
        f["u_shadow"].write(arr.tobytes())
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.disable(moderngl.CULL_FACE)
        self._floor_vao.render()
        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)
        self.floor_col = tuple(map(float, col))
