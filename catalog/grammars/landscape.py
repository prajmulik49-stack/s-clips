"""landscape: igloo, volcano, waterfall (spec v3 section 3) - toy-sized scenery with a face.

Identity per kind. igloo: a snow dome built of brick rows with a low tunnel entrance and a dark doorway, on a snow base.
volcano: a steep cone with a crater at the top, glowing lava in the crater and running down the slopes, smoke puffs above.
waterfall: a rocky cliff stack with a vertical blue ribbon of water falling from the top ledge into a pool with foam at the bottom.
Heights, slopes, brick sizes, lava streams, rock layers, colours and the number of puffs/rocks are all sampled.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, QUAD, QUARTER_TURN, RING_L, SEG_L, SEG_M, TAU
from engine.core.params import P
from engine.creative import kit, shapes
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hsv, normalise, register, vcolor
from engine.geom.material import Material
from engine.geom.mesh import merge
from engine.unique.genome import Spec

KINDS = ["igloo", "volcano", "waterfall"]


class Landscape(Grammar):
    name = "landscape"
    required_parts = ("body",)
    spec = Spec([
        P(KINDS, "kind", w=0.0001),
        P((0.6, 1.0), "h"), P((0.8, 1.3), "w"), P((0.7, 1.0), "round", w=0.5), P((0.0, 1.0), "recipe_strength", w=0.4),
        P((4, 9), "rows", integer=True, w=0.5), P((0.17, 0.28), "door_w", w=0.6), P((0.2, 0.5), "tunnel_l", w=0.6), P((0.0, 1.0), "icicles", w=0.4),
        P((0.35, 0.6), "crater_r"), P((2, 4), "n_lava", integer=True, w=0.5), P((2, 5), "n_smoke", integer=True, w=0.5), P((0.0, 1.0), "lava_glow", w=0.4), P((0.0, 1.0), "rocky", w=0.5),
        P((3, 5), "layers", integer=True, w=0.5), P((0.2, 0.45), "fall_w"), P((0.0, 1.0), "pool", w=0.5), P((3, 7), "n_rock", integer=True, w=0.4), P((0.0, 1.0), "trees", w=0.4),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P((0.0, 1.0), "sat1", w=0.5), P((0.4, 1.0), "val1", w=0.5), P((0.3, 1.0), "sat2", w=0.4), P((0.5, 1.0), "val2", w=0.4),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((0.4, 0.7), "eye_y", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        kind = word if word in KINDS else "igloo"
        r: dict = {"kind": [kind]}
        if kind == "igloo":
            r.update({"hue1": P.hue([(0.52, 0.62, 3), (0.0, 1.0, 1)], "h"), "sat1": P((0.0, 0.18), "x"), "val1": P((0.9, 1.0), "x"), "rows": P((5, 9), "x", integer=True)})
        elif kind == "volcano":
            r.update({"hue1": P.hue([(0.04, 0.1, 3), (0.0, 0.04, 1), (0.6, 0.7, 1)], "h"), "sat1": P((0.15, 0.5), "x"), "val1": P((0.25, 0.55), "x"), "h": P((0.8, 1.0), "x"),
                      "lava_glow": P((0.5, 1.0), "x"), "n_lava": P((2, 4), "x", integer=True), "hue2": P.hue([(0.22, 0.36, 1)], "h"), "sat2": P((0.4, 0.7), "x"), "val2": P((0.45, 0.7), "x")})
        else:
            r.update({"hue1": P.hue([(0.06, 0.12, 2), (0.55, 0.65, 1), (0.0, 1.0, 1)], "h"), "sat1": P((0.1, 0.4), "x"), "val1": P((0.4, 0.7), "x"), "hue2": P.hue([(0.5, 0.58, 1)], "h"),
                      "sat2": P((0.45, 0.85), "x"), "val2": P((0.85, 1.0), "x"), "h": P((0.85, 1.1), "x")})
        return r

    def _build(self, g: dict, word: str) -> Built:
        c1 = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "c1")
        c2 = kit.tint(hsv(g["hue2"], g["sat2"], g["val2"]), "c2")
        return getattr(self, "_" + g["kind"])(g, c1, c2, word)

    def _done(self, out, eye_pos, er, g, word, kind) -> Built:
        out, ep, er2, eg, s = normalise(out, np.asarray(eye_pos, np.float64), er, er * P((2.1, 2.5), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": kind})

    # ── igloo ────────────────────────────────────────────────────────────────
    def _igloo(self, g, c1, c2, word):
        R = g["w"] * P((0.45, 0.55), "dome.r")
        H = R * P((1.2, 1.5), "dome.h")
        th = np.linspace(0, np.pi / 2, RING_L // 2 + 2)
        prof = [(0.0, 0.0), (R, 0.0)] + [(R * np.cos(t) if t < np.pi / 2 - EPS else 0.0, H * np.sin(t)) for t in th[1:]]
        prof[-1] = (0.0, H)
        dome = prim.lathe(np.array(prof), SEG_L, cap_ends=True)
        rows = int(g["rows"])
        mortar = tuple(P((0.45, 0.65), "br.mortar") * x for x in c1)
        dome = dome.colored(mortar)
        meshes = [dome]
        for r in range(rows):                               # real bricks: rows of rounded blocks on the dome, offset row by row
            th = (r + 0.5) / rows * (np.pi / 2) * P((0.9, 0.97), "br.span")
            rr, yy = R * np.cos(th), H * np.sin(th)
            n_r = max(int(round(TAU * rr / (R * P((0.3, 0.4), "br.w")))), QUAD)
            bh = H * (np.pi / 2) / rows * P((0.8, 0.9), "br.h")
            pitch = np.degrees(np.arctan2(R * np.sin(th), H * np.cos(th)))
            for i in range(n_r):
                a = TAU * (i + 0.5 * (r % 2)) / n_r
                bw = TAU * rr / n_r * P((0.8, 0.9), "br.fill")
                meshes.append(shapes.box((rr * np.cos(a), yy, rr * np.sin(a)), (bw, bh, R * P((0.08, 0.13), "br.d")), kit.tint(c1, "brick"), "brick", rnd=P((0.3, 0.5), "br.r"),
                                         rot=(-pitch, P((79.2, 100.8), "k81c54") - np.degrees(a), 0.0)))
        body_mesh = merge(meshes)
        out = [Part(body_mesh, kit.matte("dome.mat"), "body")]
        tw, tl = R * g["door_w"] * P((1.1, 1.4), "tun.w"), R * g["tunnel_l"] * P((1.0, 1.4), "tun.l") + R * P((0.5, 0.7), "tun.base")
        tun = shapes.ell((0, 0.0, R * P((0.75, 0.9), "tun.z")), (tw, tw * P((0.85, 1.05), "tun.h"), tl / 2 * P((0.9, 1.1), "tun.d")), c1, "tunnel", e=(P((0.5, 0.8), "tun.e"), 1.0))
        out.append(Part(tun, kit.matte("tun.mat"), "tunnel"))
        door_c = np.array([0.0, tw * P((0.1, 0.3), "door.y"), R * P((0.75, 0.9), "tun.z2") + tl / 2 * P((0.8, 0.95), "door.z")])
        out.append(Part(shapes.ell(door_c, (tw * P((0.6, 0.75), "door.w"), tw * P((0.6, 0.8), "door.h"), tw * P((0.12, 0.2), "door.d")), (P((0.04, 0.1), "dr.r"), P((0.05, 0.12), "dr.g"), P((0.1, 0.2), "dr.b")), "door"), kit.matte("door.mat"), "door"))
        out.append(Part(shapes.ell((0, -P((0.01, 0.03), "base.y"), R * P((0.1, 0.25), "base.z")), (R * P((1.08, 1.2), "base.w"), P((0.03, 0.06), "base.h"), R * P((1.1, 1.35), "base.d")), tuple(min(1.0, x * P((0.9, 1.0), "snow.k") + P((0.0, 0.05), "snow.l")) for x in c1), "snow"), kit.matte("snow.mat"), "snow"))
        if g["icicles"] > P((0.4, 0.6), "ic.gate"):
            for i in range(P((3, 6), "ic.n", integer=True)):
                x = (i - 2) * tw * P((0.35, 0.5), "ic.dx")
                out.append(Part(shapes.cone_at((x, tw * P((1.5, 1.8), "ic.y"), door_c[2] - tw * P((0.2, 0.4), "ic.z")), tw * P((0.05, 0.08), "ic.r"), tw * P((0.2, 0.4), "ic.h"), (P((0.85, 0.95), "ic.c"),) * 3, "icicle", rot=(P((158.4, 201.6), "k94c225") * 1, 0, 0)),
                                kit.glossy("ic.mat"), "icicle"))
        er = R * P((0.12, 0.17), "eye.k") * g["eye_scale"]
        return self._done(out, np.array([0.0, H * P((0.6, 0.72), "eye.y"), R * P((0.66, 0.74), "eye.z")]), er, g, word, "igloo")

    # ── volcano ──────────────────────────────────────────────────────────────
    def _volcano(self, g, c1, c2, word):
        R, H = g["w"] * P((0.5, 0.65), "cone.r"), g["h"] * P((0.7, 0.9), "cone.h")
        Rt = R * g["crater_r"] * P((0.7, 0.95), "cone.top")
        mid = P((0.4, 0.6), "cone.mid")
        prof = np.array([[0.0, 0.0], [R, 0.0], [R * (mid + P((0.0, 0.1), "cone.bulge")), H * P((0.4, 0.55), "cone.my")], [Rt, H], [Rt * P((0.7, 0.8), "cr.in"), H * P((0.9, 0.96), "cr.dip")],
                         [Rt * P((0.3, 0.5), "cr.in2"), H * P((0.84, 0.9), "cr.dip2")], [0.0, H * P((0.82, 0.88), "cr.apex")]])
        cone = prim.lathe(prof, SEG_L, cap_ends=True)
        cone = prim.noise_displace(cone, P((2.0, 3.5), "rock.f"), R * g["rocky"] * P((0.03, 0.07), "rock.a"), P((1, 9999), "rock.seed", integer=True))
        rock_dark = tuple(P((0.5, 0.7), "rk.dk") * x for x in c1)

        def rock(pos, nrm):
            u = np.clip(pos[:, 1] / max(H, EPS), 0, 1)[:, None]
            n = prim.value_noise3(pos * P((4.0, 7.0), "rk.nf"), P((1, 9999), "rk.seed", integer=True))[:, None]
            base = np.array(c1) * (1 - u * P((0.2, 0.4), "rk.top")) + np.array(rock_dark) * u * P((0.2, 0.5), "rk.k2")
            return np.clip(base * (1 + n * P((0.1, 0.25), "rk.n")), 0, 1)
        vcolor(cone, rock)
        out = [Part(cone, kit.matte("cone.mat"), "body")]
        lava = (P((0.95, 1.0), "lv.r"), P((0.3, 0.5), "lv.g"), P((0.0, 0.1), "lv.b"))
        lmat = Material(tint=(1, 1, 1), spec=P((0.4, 0.7), "lv.spec"), shin=P((30.0, 60.0), "lv.shin"), rim=0.0, emit=g["lava_glow"] * P((0.5, 0.9), "lv.emit"))
        out.append(Part(shapes.ell((0, H * P((0.91, 0.96), "pool.y"), 0), (Rt * P((0.7, 0.85), "pool.r"), P((0.02, 0.04), "pool.h"), Rt * P((0.7, 0.85), "pool.r2")), lava, "lavapool"), lmat, "lava"))
        n_l = int(g["n_lava"])
        for i in range(n_l):
            a = TAU * (i + P((0.0, 1.0), "lv.a")) / n_l
            r_end, y_end = R * P((0.7, 0.88), "lv.end"), H * P((0.1, 0.3), "lv.ye")
            pts = []
            for t in np.linspace(0, 1, SEG_M // 2 + 2):
                rr = Rt + (r_end - Rt) * t + R * P((-0.015, 0.015), "lv.w")
                yy = H + (y_end - H) * t ** P((0.9, 1.2), "lv.pow")
                pts.append((np.cos(a + t * P((-0.3, 0.3), "lv.curl")) * rr * P((1.02, 1.08), "lv.out"), yy, np.sin(a + t * P((-0.3, 0.3), "lv.curl2")) * rr * P((1.02, 1.08), "lv.out2")))
            out.append(Part(shapes.chain(np.array(pts), R * P((0.05, 0.08), "lv.r0"), R * P((0.025, 0.045), "lv.r1"), lava, f"stream{i}"), lmat, "lava"))
        n_s = int(g["n_smoke"])
        for i in range(n_s):
            f = i / max(n_s - 1, 1)
            out.append(Part(shapes.blob((P((-0.1, 0.1), "sm.x") * R * (1 + f), H * (P((0.924, 1.176), "k133c84") + P((0.22, 0.28), "k133c91") * f) + R * P((0.05, 0.15), "sm.y"), P((-0.08, 0.08), "sm.z") * R), R * (P((0.12, 0.17), "sm.r") + P((0.0704, 0.0896), "k133c194") * f),
                                            tuple(P((0.55, 0.8), "sm.c") * x for x in (1, 1, 1)), f"smoke{i}"), kit.matte("sm.mat"), "smoke"))
        out.append(Part(shapes.ell((0, -P((0.01, 0.03), "gr.y"), 0), (R * P((1.2, 1.4), "gr.w"), P((0.03, 0.06), "gr.h"), R * P((1.2, 1.4), "gr.d")), c2, "ground"), kit.matte("gr.mat"), "ground"))
        er = R * P((0.12, 0.17), "eye.k") * g["eye_scale"]
        ey = H * g["eye_y"] * P((0.55, 0.7), "eye.k2")
        rr_here = R + (Rt - R) * (ey / max(H, EPS)) * P((0.7, 0.9), "eye.slope")
        return self._done(out, np.array([0.0, ey, rr_here * P((0.82, 0.9), "eye.z")]), er, g, word, "volcano")

    # ── waterfall ────────────────────────────────────────────────────────────
    def _waterfall(self, g, c1, c2, word):
        W, H = g["w"] * P((1.0, 1.3), "cliff.w"), g["h"] * P((1.0, 1.3), "cliff.h")
        rock = np.array(c1)
        out: list[Part] = []
        wall_d = W * P((0.35, 0.5), "wall.d")
        wall = shapes.box((0, H / 2, -wall_d / 2), (W * P((1.3, 1.6), "wall.w"), H, wall_d), tuple(np.clip(rock * P((0.85, 1.1), "wall.v"), 0, 1)), "wall", rnd=P((0.2, 0.35), "wall.r"))
        vcolor(wall, lambda pos, nrm: np.clip(np.tile(rock, (len(pos), 1)) * (P((0.704, 0.896), "k150c78") + P((0.264, 0.336), "k150c84") * prim.value_noise3(pos * P((3.0, 6.0), "wall.nf"), P((1, 9999), "wall.seed", integer=True))[:, None]), 0, 1))
        out.append(Part(wall, kit.matte("wall.mat"), "body"))
        n_l = int(g["layers"])
        for i in range(n_l - 1):                           # ledges and boulders stepping out of the wall on both sides
            side = -1.0 if i % 2 == 0 else 1.0
            lw, lh = W * P((0.25, 0.4), "led.w"), H * P((0.18, 0.28), "led.h")
            out.append(Part(shapes.box((side * W * P((0.55, 0.75), "led.x"), lh / 2 + H * P((0.0, 0.5), "led.y") * (i + 1) / n_l, W * P((0.0, 0.1), "led.z")), (lw, lh, wall_d * P((0.8, 1.1), "led.d")),
                                       tuple(np.clip(rock * P((0.75, 1.1), "led.v"), 0, 1)), f"ledge{i}", rnd=P((0.3, 0.5), "led.r")), kit.matte("led.mat"), "cliff"))
        out.append(Part(shapes.ell((0, H * P((0.96, 1.02), "lip.y"), -wall_d * P((0.2, 0.4), "lip.z")), (W * P((0.3, 0.42), "lip.w"), H * P((0.04, 0.07), "lip.h"), wall_d * P((0.5, 0.7), "lip.d")), tuple(np.clip(rock * P((0.968, 1.232), "k158c219"), 0, 1)), "lip"), kit.matte("lip.mat"), "cliff"))
        water = (P((0.45, 0.6), "wt.r"), P((0.75, 0.88), "wt.g"), P((0.95, 1.0), "wt.b"))
        wmat = Material(tint=(1, 1, 1), spec=P((0.7, 1.0), "wt.spec"), shin=P((60.0, 110.0), "wt.shin"), rim=P((0.2, 0.4), "wt.rim"), emit=P((0.15, 0.3), "wt.emit"))
        fw = g["fall_w"] * W * P((1.0, 1.4), "fall.k")
        top, bot = H * P((0.92, 0.98), "fall.top"), H * P((0.08, 0.14), "fall.bot")
        zf = W * P((0.02, 0.06), "fall.z")
        out.append(Part(shapes.ell((0, (top + bot) / 2, zf), (fw / 2, (top - bot) / 2, W * P((0.025, 0.04), "fall.t")), water, "fall", e=(P((0.5, 0.8), "fall.e"), 1.0)), wmat, "water"))
        for k in range(P((2, 3), "streak.n", integer=True)):
            xs = (k - 0.5) * fw * P((0.25, 0.4), "streak.x")
            out.append(Part(shapes.ell((xs, (top + bot) / 2 + H * P((-0.05, 0.05), "streak.dy"), zf + W * P((0.02, 0.035), "streak.z")), (fw * P((0.07, 0.11), "streak.w"), (top - bot) / 2 * P((0.8, 0.95), "streak.h"), W * P((0.012, 0.02), "streak.t")),
                                       tuple(min(1.0, x * P((1.0, 1.1), "streak.c")) for x in water), f"streak{k}"), wmat, "water"))
        pool_c = np.array([0.0, H * P((0.04, 0.07), "pool.y"), zf + W * P((0.2, 0.3), "pool.z")])
        out.append(Part(shapes.ell(pool_c, (W * P((0.5, 0.7), "pool.w") * (P((0.616, 0.784), "k170c75") + 0.5 * g["pool"]), H * P((0.02, 0.04), "pool.h"), W * P((0.3, 0.42), "pool.d")), water, "pool"), wmat, "pool"))
        for i in range(P((3, 6), "foam.n", integer=True)):
            out.append(Part(shapes.blob((P((-0.2, 0.2), "fm.x") * fw, H * P((0.07, 0.13), "fm.y"), zf + W * P((0.04, 0.12), "fm.z")), W * P((0.05, 0.09), "fm.r"), (P((0.92, 1.0), "fm.c"),) * 3, f"foam{i}"), kit.matte("fm.mat"), "foam"))
        for i in range(int(g["n_rock"])):
            side = -1.0 if i % 2 == 0 else 1.0
            out.append(Part(shapes.ell((side * W * P((0.5, 0.85), "rk.x"), H * P((0.03, 0.07), "rk.y"), zf + W * P((0.15, 0.4), "rk.z")), (W * P((0.07, 0.12), "rk.w"), H * P((0.05, 0.09), "rk.h"), W * P((0.07, 0.12), "rk.d")), tuple(np.clip(rock * P((0.7, 1.0), "rk.v"), 0, 1)), f"rock{i}"),
                            kit.matte("rock.mat"), "rock"))
        if g["trees"] > P((0.4, 0.6), "tr.gate"):
            for sgn in (-1.0, 1.0):
                out.append(Part(shapes.cone_at((sgn * W * P((0.3, 0.6), "tr.x"), H * P((0.98, 1.02), "tr.y"), -wall_d * P((0.2, 0.5), "tr.z")), W * P((0.07, 0.1), "tr.r"), W * P((0.2, 0.3), "tr.h"),
                                               (P((0.1, 0.3), "tr.cr"), P((0.5, 0.75), "tr.cg"), P((0.1, 0.3), "tr.cb")), "tree"), kit.matte("tree.mat"), "tree"))
        er = W * P((0.07, 0.1), "eye.k") * g["eye_scale"]
        return self._done(out, np.array([P((-0.05, 0.05), "eye.x") * W, H * P((0.8, 0.9), "eye.y"), zf + W * P((0.06, 0.1), "eye.z") + er * P((0.2, 0.5), "eye.out")]), er, g, word, "waterfall")


register(Landscape())
__all__ = ["Landscape", "KINDS", "QUARTER_TURN"]
