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
uniform float u_wrap; uniform float u_rim_pow; uniform float u_fill; uniform float u_expo; uniform float u_spec_gain;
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
  float wrap = clamp((dot(n, L) + u_wrap) / (1.0 + u_wrap), 0.0, 1.0);
  float fillw = clamp(dot(n, normalize(vec3(-L.x, 0.2, L.z * 0.5 + 0.5))) * 0.5 + 0.5, 0.0, 1.0);
  vec3 amb = mix(u_ground, u_sky, n.y * 0.5 + 0.5);
  vec3 col = albedo * (amb + u_key_col * wrap + u_fill_col * fillw * u_fill) * u_expo;
  vec3 V = normalize(u_eye - v_w);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(n, H), 0.0), u_shin) * u_spec * u_spec_gain * (0.35 + 0.65 * wrap);
  float rim = pow(1.0 - max(dot(n, V), 0.0), u_rim_pow) * u_rim;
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
uniform vec2 u_aspect; uniform float u_t; uniform float u_vig; uniform float u_grain;
uniform int u_ltype[3]; uniform vec3 u_lcol[3]; uniform vec4 u_lp[3];
in vec2 v_uv; out vec4 o;
float h2(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }
float fbm(vec2 p){ float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++) { s += a * vn(p); p *= 2.03; a *= 0.5; } return s; }
vec3 layer(int type, vec3 c, vec3 col, vec4 p, vec2 uv){
  vec2 q = vec2(uv.x * u_aspect.x, uv.y);
  if (type == 1) { float n = fbm(vec2(q.x * p.x + u_t * p.z, q.y * p.x * 1.7)); float band = smoothstep(p.y - 0.18, p.y, uv.y) * smoothstep(p.y + 0.30, p.y, uv.y);
                   return mix(c, col, smoothstep(0.42, 0.72, n) * band * p.w); }
  if (type == 2) { float h = p.y + 0.05 * sin(q.x * p.x + u_t * p.z) + 0.03 * sin(q.x * p.x * 2.3 + 1.3) + 0.015 * sin(q.x * p.x * 5.1);
                   return mix(c, col, smoothstep(h + 0.004, h - 0.004, uv.y) * p.w); }
  if (type == 3) { vec2 cell = floor(q * p.x * 40.0); float r = h2(cell); float tw = 0.5 + 0.5 * sin(u_t * 3.0 + r * 40.0);
                   vec2 f = fract(q * p.x * 40.0) - 0.5; float d = smoothstep(0.28, 0.0, length(f));
                   return mix(c, col, step(0.97, r) * tw * d * smoothstep(0.25, 0.7, uv.y) * p.w); }
  if (type == 4) { float s = step(0.5, fract((q.x + q.y * 0.6) * p.x + u_t * p.z)); return mix(c, col, s * p.w * 0.35); }
  if (type == 5) { vec2 g = q * p.x * 8.0; g.y += u_t * p.z; vec2 cell = floor(g); vec2 f = fract(g) - 0.5; float rad = 0.12 + 0.22 * h2(cell);
                   float a = smoothstep(rad, rad - 0.05, length(f)) * step(0.55, h2(cell + 7.0)); return mix(c, col, a * p.w * 0.6); }
  return c;
}
void main(){
  float y = v_uv.y;
  vec3 c = y > u_horizon ? mix(u_mid, u_top, smoothstep(u_horizon, 1.0, y)) : mix(u_bot, u_mid, smoothstep(0.0, u_horizon, y));
  float g = exp(-pow(length((v_uv - u_glow) * u_aspect) * 2.2, 2.0));
  c += u_glow_col * g * 0.35;
  for (int i = 0; i < 3; i++) c = layer(u_ltype[i], c, u_lcol[i], u_lp[i], v_uv);
  vec2 d = (v_uv - 0.5) * u_aspect;
  c *= 1.0 - u_vig * dot(d, d);
  c += (h2(gl_FragCoord.xy + u_t) - 0.5) * u_grain;
  o = vec4(c, 1.0);
}
"""

OVERLAY_VS = """
#version 330
uniform vec4 u_rect;            // x, y, w, h in NDC (-1..1)
uniform float u_rot; uniform float u_asp;
in vec2 in_uv; out vec2 v_uv;
void main(){ v_uv = in_uv; vec2 c = u_rect.xy + u_rect.zw * 0.5; vec2 d = (in_uv - 0.5) * u_rect.zw; d.x *= u_asp;
  float cs = cos(u_rot), sn = sin(u_rot); d = vec2(cs * d.x - sn * d.y, sn * d.x + cs * d.y); d.x /= u_asp; gl_Position = vec4(c + d, 0.0, 1.0); }
"""
OVERLAY_FS = """
#version 330
uniform sampler2D u_tex; uniform float u_alpha;
in vec2 v_uv; out vec4 o;
void main(){ vec4 t = texture(u_tex, vec2(v_uv.x, 1.0 - v_uv.y)); o = vec4(t.rgb, t.a * u_alpha); }
"""
COMP_VS = """
#version 330
out vec2 v_uv;
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); v_uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""
COMP_FS = """
#version 330
uniform sampler2D u_a; uniform sampler2D u_b; uniform float u_t; uniform int u_kind; uniform vec2 u_aspect; uniform float u_flash;
in vec2 v_uv; out vec4 o;
void main(){
  vec3 a = texture(u_a, v_uv).rgb, b = texture(u_b, v_uv).rgb;
  float m;                                                    // 0 -> scene A, 1 -> scene B
  if (u_kind == 0) m = step(v_uv.x, u_t);
  else if (u_kind == 1) m = step(length((v_uv - 0.5) * u_aspect), u_t * 1.2);
  else m = step(v_uv.y, u_t);
  vec3 c = mix(a, b, m) + vec3(u_flash) * (1.0 - abs(2.0 * u_t - 1.0)) * step(0.001, u_t) * step(u_t, 0.999);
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
uniform float u_refl; uniform vec3 u_haze; uniform vec4 u_shadow[8]; uniform int u_nshadow; uniform float u_fog;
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
  c = mix(c, u_haze, clamp(dist * 0.012 * (0.3 + 1.7 * u_fog), 0.0, 0.5));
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
        self._ucache: dict = {}
        self._last_mat: Material | None = None
        self._last_reflect: bool | None = None
        self.sky = ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.floor = ctx.program(vertex_shader=FLOOR_VS, fragment_shader=FLOOR_FS)
        self._sky_vao = ctx.vertex_array(self.sky, [])
        self.overlay = ctx.program(vertex_shader=OVERLAY_VS, fragment_shader=OVERLAY_FS)
        self.comp = ctx.program(vertex_shader=COMP_VS, fragment_shader=COMP_FS)
        self._comp_vao = ctx.vertex_array(self.comp, [])
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], np.float32)
        self._quad_vbo = ctx.buffer(uv.tobytes())
        self._quad_vao = ctx.vertex_array(self.overlay, [(self._quad_vbo, "2f", "in_uv")])
        self._unit_sphere: GPUMesh | None = None
        quad = np.array([[-60, 0, -60], [60, 0, -60], [60, 0, 60], [-60, 0, -60], [60, 0, 60], [-60, 0, 60]], np.float32)
        self._floor_vbo = ctx.buffer(quad.tobytes())
        self._floor_vao = ctx.vertex_array(self.floor, [(self._floor_vbo, "3f", "in_pos")])
        self.view = np.eye(4, dtype=np.float32)
        self.proj = np.eye(4, dtype=np.float32)
        self.eye = np.zeros(3, np.float32)
        self.lights = Lights()
        self.floor_y = 0.0
        self.floor_col = (0.80, 0.82, 0.88)
        self.look = None
        self.set_look(None)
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

    def set_look(self, look) -> None:
        """Shader-wide look uniforms (wrap, rim power, fill, exposure, specular gain, vignette, grain) - sampled per video / scene."""
        self.look = look
        v = {"wrap": 0.45, "rim_pow": 3.0, "fill": 0.45, "expo": 1.0, "spec_gain": 1.0, "vig": 0.18, "grain": 0.004}
        if look is not None:
            v.update({k: getattr(look, k) for k in v})
        p = self.prog
        p["u_wrap"].value, p["u_rim_pow"].value, p["u_fill"].value = v["wrap"], v["rim_pow"], v["fill"]
        p["u_expo"].value, p["u_spec_gain"].value = v["expo"], v["spec_gain"]
        self._vig, self._grain = v["vig"], v["grain"]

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

    def _u(self, name: str, value) -> None:
        """Write a uniform only when it changed since the last draw (python-side uniform writes dominate CPU time otherwise)."""
        if self._ucache.get(name) != value:
            self.prog[name].value = value
            self._ucache[name] = value

    def draw(self, gm: GPUMesh, model: np.ndarray, mat: Material, reflect: bool = False) -> None:
        p = self.prog
        mvp = self.proj @ self.view @ model
        p["u_mvp"].write(to_gl(mvp))
        p["u_model"].write(to_gl(model))
        self._u("u_eye", tuple(float(x) for x in self.eye))
        self._u("u_reflect", 1.0 if reflect else 0.0)
        self._u("u_floor_y", self.floor_y)
        self._u("u_floor_col", tuple(self.floor_col))
        self._u("u_fade", 0.9)
        if mat is not self._last_mat:
            self._apply_material(mat)
            self._last_mat = mat
        if reflect != self._last_reflect:
            self.ctx.front_face = "cw" if reflect else "ccw"
            self._last_reflect = reflect
        gm.vao.render()

    def unit_sphere(self) -> GPUMesh:
        """One shared unit sphere (eyes and other tiny parts are this mesh with a local transform)."""
        if self._unit_sphere is None:
            from engine.geom import primitives as P
            self._unit_sphere = self.upload(P.sphere(1.0, 14, 22).colored((1, 1, 1)))
        return self._unit_sphere

    def draw_sky(self, top, mid, bot, horizon: float = 0.42, glow=(0.5, 0.75), glow_col=(1.0, 0.95, 0.85),
                 layers=None, t: float = 0.0) -> None:
        self.ctx.disable(moderngl.DEPTH_TEST)
        s = self.sky
        s["u_top"].value, s["u_mid"].value, s["u_bot"].value = (tuple(map(float, c)) for c in (top, mid, bot))
        s["u_horizon"].value = horizon
        s["u_glow"].value = glow
        s["u_glow_col"].value = tuple(map(float, glow_col))
        s["u_aspect"].value = (self.gl.W / self.gl.H, 1.0)
        s["u_t"].value = float(t)
        s["u_vig"].value, s["u_grain"].value = self._vig, self._grain
        ls = list(layers or [])[:3]
        while len(ls) < 3:
            ls.append((0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))
        s["u_ltype"].value = tuple(int(x[0]) for x in ls)
        s["u_lcol"].value = tuple(tuple(float(c) for c in x[1]) for x in ls)
        s["u_lp"].value = tuple(tuple(float(c) for c in x[2]) for x in ls)
        self._sky_vao.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def draw_floor(self, col, col2=None, kind: str = "plain", scale: float = 1.0, reflectivity: float = 0.55,
                   haze=(0.85, 0.88, 0.95), shadows: list[tuple[float, float, float, float]] | None = None, fog: float = 0.5) -> None:
        f = self.floor
        f["u_vp"].write(to_gl(self.proj @ self.view))
        f["u_eye"].value = tuple(float(x) for x in self.eye)
        f["u_col"].value = tuple(map(float, col))
        f["u_col2"].value = tuple(map(float, col2 if col2 is not None else col))
        f["u_kind"].value = {"plain": 0, "checker": 1, "stripes": 2}[kind]
        f["u_scale"].value = scale
        f["u_refl"].value = reflectivity
        f["u_haze"].value = tuple(map(float, haze))
        f["u_fog"].value = float(fog)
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

    # ── 2-D overlay + two-scene composite ───────────────────────────────────
    def draw_overlay(self, tex: moderngl.Texture, cx: float, cy: float, w: float, h: float, alpha: float = 1.0, rot_deg: float = 0.0) -> None:
        """Textured RGBA quad centred at (cx, cy) with size (w, h), all in NDC (-1..1)."""
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        tex.use(0)
        self.overlay["u_tex"].value = 0
        self.overlay["u_alpha"].value = float(alpha)
        self.overlay["u_rect"].value = (cx - w / 2, cy - h / 2, w, h)
        self.overlay["u_rot"].value = float(np.radians(rot_deg))
        self.overlay["u_asp"].value = self.gl.W / self.gl.H
        self._quad_vao.render()
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

    def composite(self, tex_a: moderngl.Texture, tex_b: moderngl.Texture, t: float, kind: int, target, flash: float = 0.0) -> None:
        """Blend two resolved scenes with a wipe (kind 0 horizontal, 1 circle, 2 vertical) into ``target`` (a framebuffer)."""
        target.use()
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        tex_a.use(0)
        tex_b.use(1)
        c = self.comp
        c["u_a"].value, c["u_b"].value = 0, 1
        c["u_t"].value, c["u_kind"].value = float(t), int(kind)
        c["u_aspect"].value = (self.gl.W / self.gl.H, 1.0)
        c["u_flash"].value = float(flash)
        self._comp_vao.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
