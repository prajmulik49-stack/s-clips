"""tentacle: octopus and jellyfish (spec v3 section 3).

Identity per kind. octopus: a tall rounded head (mantle) with a face, EIGHT curling tentacles that fan out along the ground.
jellyfish: a scalloped bell dome, an inner lighter core, many thin wavy tentacles and a few thick frilly oral arms hanging below.
Counts, lengths, curls, waves, scallops and colours are sampled; the kind and the tentacle family are the identity.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, QUAD, RING_L, SEG_L, SEG_M, SEG_S, TAU
from engine.core.params import P
from engine.creative import kit, shapes
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hsv, normalise, register, vcolor
from engine.unique.genome import Spec

KINDS = ["octopus", "jellyfish"]
PATTERNS = ["solid", "spots", "gradient", "stripes", "patches"]


class Tentacle(Grammar):
    name = "tentacle"
    required_parts = ("body", "tentacle")
    spec = Spec([
        P(KINDS, "kind", w=0.0001),
        P((0.8, 1.2), "head_h"), P((0.7, 1.1), "head_w"), P((0.8, 1.0), "round", w=0.5), P((0.0, 1.0), "recipe_strength", w=0.4),
        P((6, 8), "n_tent", integer=True, w=0.5), P((0.5, 1.3), "tent_len"), P((0.0, 1.0), "curl"), P((0.0, 1.0), "spread"), P((0.0, 1.0), "wave", w=0.6),
        P((0.5, 1.0), "tent_r", w=0.6), P((0.0, 1.0), "cups", w=0.5),
        P((8, 14), "n_thin", integer=True, w=0.5), P((3, 5), "n_arm", integer=True, w=0.4), P((0.0, 1.0), "scallop"), P((6, 12), "n_scallop", integer=True, w=0.3),
        P((0.5, 1.0), "bell_h", w=0.6), P((0.0, 1.0), "core", w=0.4),
        P(PATTERNS, "pattern"), P((2.0, 8.0), "pat_scale", w=0.5), P((0.3, 0.9), "pat_amount", w=0.4),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P((0.35, 1.0), "sat1", w=0.6), P((0.6, 1.0), "val1", w=0.6),
        P((0.3, 1.0), "sat2", w=0.4), P((0.6, 1.0), "val2", w=0.4),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((0.2, 0.55), "eye_y", w=0.4),
        P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        kind = "jellyfish" if word in ("jellyfish", "jelly fish") else "octopus"
        r: dict = {"kind": [kind]}
        if kind == "octopus":
            r.update({"n_tent": P((8, 8), "x", integer=True), "hue1": P.hue([(0.9, 1.0, 2), (0.0, 0.05, 2), (0.7, 0.85, 2), (0.45, 0.6, 1), (0.08, 0.12, 1)], "h"), "curl": P((0.3, 1.0), "x")})
        else:
            r.update({"sat1": P((0.25, 0.7), "x"), "val1": P((0.8, 1.0), "x"), "bell_h": P((0.55, 1.0), "x"), "hue1": P.hue([(0.8, 1.0, 2), (0.45, 0.65, 2), (0.0, 0.1, 1)], "h")})
        return r

    def _build(self, g: dict, word: str) -> Built:
        c1 = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "c1")
        c2 = kit.tint(hsv(g["hue2"], g["sat2"], g["val2"]), "c2")
        lite = tuple(min(1.0, c * P((0.35, 0.55), "lite.mix") + P((0.4, 0.55), "lite.lift")) for c in c1)
        return (self._octopus if g["kind"] == "octopus" else self._jelly)(g, c1, c2, lite, word)

    def _tentacle(self, root, ang: float, length: float, r0: float, curl: float, wave: float, spread: float, floor_y: float, rgb, key: str):
        """Tube path from under the head: out along the ground, a sideways wave, and a curl up at the tip."""
        k = SEG_M
        t = np.linspace(0, 1, k)
        out_r = length * (P((0.5, 0.7), f"{key}.o") + P((0.352, 0.448), "k58c54") * spread) * t ** P((0.7, 1.0), f"{key}.pow")
        drop = (root[1] - floor_y) * np.sin(np.minimum(t * P((1.6, 2.4), f"{key}.d"), 1.0) * np.pi / 2)
        w = wave * length * P((0.05, 0.12), f"{key}.wa") * np.sin(t * TAU * P((0.9, 1.6), f"{key}.wf") + ang)
        tip = np.clip((t - P((0.6, 0.75), f"{key}.tipu")) / P((0.25, 0.4), f"{key}.tipw"), 0, 1)
        lift = curl * length * P((0.15, 0.3), f"{key}.lift") * tip ** 2
        fwd = curl * length * P((0.06, 0.14), f"{key}.cf") * np.sin(tip * np.pi)
        rr = np.sqrt(root[0] ** 2 + root[2] ** 2) + out_r + fwd
        a = ang + w / max(length, EPS)
        path = np.stack([rr * np.cos(a), root[1] - drop + lift, rr * np.sin(a)], 1)
        rad = r0 * (1 - t * P((0.8, 0.9), f"{key}.taper")) + EPS
        return kit.painted(prim.tube(path, rad, SEG_S), rgb, key), path

    # ── octopus ──────────────────────────────────────────────────────────────
    def _octopus(self, g, c1, c2, lite, word):
        hh, hw = g["head_h"], g["head_w"]
        lift = hh * P((0.18, 0.26), "lift.k")
        head = prim.superellipsoid(1, 1, 1, g["round"], g["round"], RING_L, SEG_L)
        head = kit.put(head, (0, lift + hh * P((0.5, 0.58), "head.y"), 0), (0, 0, 0), (hw / 2, hh / 2 * P((1.0, 1.15), "head.tall"), hw / 2 * P((0.9, 1.05), "head.d")), "head", P((0.0, 1.0), "head.jam"))
        from engine.creative.recipe import shape_with_recipe
        head, _r = shape_with_recipe(head, ["bend", "taper", "inflate", "squash"], "head.recipe", g["recipe_strength"] * P((0.1, 0.3), "recipe.k"), [1])
        from engine.creative.shapes import pattern
        vcolor(head, pattern(g["pattern"], c1, c2, g["pat_scale"], g["pat_amount"], lift + hh * P((1.056, 1.344), "k79c96"), "headpat"))
        out = [Part(head, kit.glossy("head.mat"), "body")]
        n = int(g["n_tent"])
        r0 = hw * P((0.1, 0.14), "tent.r0") * (P((0.528, 0.672), "k82c47") + g["tent_r"])
        spread_k = P((0.0, 0.3), "ang.j")
        for i in range(n):
            a = TAU * (i + 0.5) / n + spread_k * TAU / n * P((-1.0, 1.0), "ang.jit")
            root = np.array([np.cos(a) * hw * P((0.28, 0.4), "root.r"), lift + hh * P((0.08, 0.16), "root.y"), np.sin(a) * hw * P((0.25, 0.36), "root.r2")])
            m, path = self._tentacle(root, a, g["tent_len"] * hw * P((0.9, 1.2), "len.k"), r0, g["curl"], g["wave"], g["spread"], r0 * P((0.9, 1.2), "floor.k"), c2 if i % 2 else c1, f"tent{i}")
            vcolor(m, pattern("gradient", c1 if i % 2 == 0 else c2, lite, 1.0, P((0.3, 0.6), "tent.grad"), lift + hh, f"tentpat{i}"))
            out.append(Part(m, kit.glossy("tent.mat"), "tentacle"))
            if g["cups"] > P((0.4, 0.6), "cup.gate"):
                n_cup = P((3, 5), "cup.n", integer=True)
                for j in range(n_cup):
                    p = path[min(len(path) - 1, 1 + (j + 1) * len(path) // (n_cup + 1))]
                    out.append(Part(shapes.blob(p + [0, -r0 * P((0.2, 0.4), "cup.y"), 0], r0 * P((0.25, 0.4), "cup.r"), lite, "cup"), kit.matte("cup.mat"), "cup"))
        eye_pos = np.array([0.0, lift + hh * (P((0.5, 0.58), "eye.y0") + P((0.132, 0.168), "k94c73") * g["eye_y"]), hw / 2 * P((0.86, 0.94), "eye.z")])
        er = hw * P((0.14, 0.19), "eye.k") * g["eye_scale"]
        return self._done(out, eye_pos, er, g, word, "octopus")

    # ── jellyfish ────────────────────────────────────────────────────────────
    def _jelly(self, g, c1, c2, lite, word):
        R, H = P((0.45, 0.6), "bell.r"), P((0.4, 0.6), "bell.h") * (0.5 + g["bell_h"])
        n_s = int(g["n_scallop"])
        sc = g["scallop"] * P((0.05, 0.12), "sc.amp")
        phi = np.linspace(0, TAU, SEG_L, endpoint=False)
        prof = [(0.0, H)]
        hpow = P((0.6, 0.9), "bell.hpow")
        ts = np.linspace(P((0.0704, 0.0896), "k106c25"), 1.0, RING_L // 2)
        for t in ts:                                          # outside of the bell: dome down to the rim
            prof.append((R * np.sin(t * np.pi / 2), H * np.cos(t * np.pi / 2) ** hpow))
        prof.append((R * P((0.9, 0.96), "rim.in"), -H * P((0.04, 0.09), "rim.dip")))
        for t in ts[::-1][:: max(1, len(ts) // QUAD)]:           # underside: back up inside the bell
            prof.append((R * P((0.8, 0.9), "in.k") * np.sin(t * np.pi / 2), H * P((0.5, 0.7), "in.h") * np.cos(t * np.pi / 2) - H * P((0.0, 0.04), "in.drop")))
        prof.append((0.0, H * P((0.45, 0.6), "in.apex")))
        rings = []
        for k, (r, y) in enumerate(prof):
            if r < EPS:
                rings.append(np.array([0.0, y, 0.0]))
                continue
            w = np.clip(1.0 - y / max(H, EPS) * 2.0, 0, 1) if y < H * 0.5 else 0.0
            rr = r * (1.0 + sc * w * np.cos(phi * n_s))
            rings.append(np.stack([rr * np.cos(phi), np.full(SEG_L, y), rr * np.sin(phi)], 1))
        bell = prim.rings_to_mesh(rings)
        from engine.creative.shapes import pattern
        vcolor(bell, pattern(g["pattern"], c1, c2, g["pat_scale"], g["pat_amount"] * P((0.6, 1.0), "bellpat.k"), H, "bellpat"))
        out = [Part(bell, kit.glossy("bell.mat"), "body")]
        if g["core"] > P((0.3, 0.5), "core.gate"):
            out.append(Part(shapes.ell((0, H * P((0.35, 0.5), "core.y"), 0), (R * P((0.3, 0.45), "core.r"), H * P((0.22, 0.3), "core.h"), R * P((0.3, 0.45), "core.d")), lite, "core"), kit.glossy("core.mat"), "core"))
        n_thin = int(g["n_thin"])
        L = g["tent_len"] * R * P((1.4, 2.0), "tent.k")
        for i in range(n_thin):
            a = TAU * i / n_thin
            x0, z0 = np.cos(a) * R * P((0.82, 0.95), "t.r"), np.sin(a) * R * P((0.82, 0.95), "t.r2")
            ll = L * P((0.7, 1.15), "t.l")
            k = SEG_M
            tt = np.linspace(0, 1, k)
            path = np.stack([x0 + np.sin(tt * TAU * P((1.2, 2.2), "t.f") + a * 3) * R * P((0.04, 0.1), "t.amp") * g["wave"], -H * P((0.044, 0.056), "k135c130") - ll * tt, z0 + np.cos(tt * TAU * P((1.2, 2.2), "t.f2") + a * 2) * R * P((0.03, 0.07), "t.amp2") * g["wave"]], 1)
            tr0, tk = R * P((0.014, 0.022), "t.r0"), P((0.616, 0.784), "k136c103")
            out.append(Part(kit.painted(prim.tube(path, lambda u: tr0 * (1 - tk * u) + EPS, SEG_S), c2 if i % 2 else lite, f"thin{i}"), kit.glossy("thin.mat"), "tentacle"))
        for i in range(int(g["n_arm"])):
            a = TAU * (i + 0.5) / g["n_arm"] + P((-0.2, 0.2), "arm.j")
            ll = L * P((0.5, 0.85), "arm.l")
            tt = np.linspace(0, 1, SEG_M)
            path = np.stack([np.cos(a) * R * P((0.15, 0.3), "arm.r") + np.sin(tt * TAU * P((0.8, 1.4), "arm.f")) * R * P((0.05, 0.1), "arm.amp"), -H * P((0.0176, 0.0224), "k141c151") - ll * tt,
                             np.full_like(tt, np.sin(a) * R * P((0.15, 0.3), "arm.r2"))], 1)
            ar0, ark = R * P((0.05, 0.08), "arm.r0"), P((0.528, 0.672), "k142c103")
            out.append(Part(kit.painted(prim.tube(path, lambda u: ar0 * (1 - ark * u) + EPS, SEG_S), c1, f"arm{i}"), kit.glossy("arm.mat"), "tentacle"))
        eye_pos = np.array([0.0, H * P((0.45, 0.62), "eye.y"), R * P((0.82, 0.9), "eye.z")])
        er = R * P((0.13, 0.18), "eye.k") * g["eye_scale"]
        return self._done(out, eye_pos, er, g, word, "jellyfish")

    def _done(self, out, eye_pos, er, g, word, kind) -> Built:
        out, ep, er2, eg, s = normalise(out, np.asarray(eye_pos, np.float64), er, er * P((2.1, 2.5), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": kind})


register(Tentacle())
__all__ = ["Tentacle", "KINDS"]
