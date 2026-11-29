"""reptile: snake, turtle, frog, dinosaur (spec v3 section 3).

Identity per kind. snake: a coiled helix tube that tapers to a point at the tail, raised head with a forked tongue.
turtle: a domed plated shell, a head on a neck at the front, four stubby legs, a small tail.
frog: wide squat body, two big eye bumps on top, folded hind legs with large webbed feet, a wide mouth line.
dinosaur: long heavy tail, a clear body plan (t-rex: big head + tiny arms, stegosaurus: back plates + tail spikes,
sauropod: very long neck) chosen by the plan gene. Every proportion, count, angle and colour is sampled.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import EPS, HALF_TURN, QUARTER_TURN, RING_L, SEG_L, SEG_M, SEG_S, TAU
from engine.core.params import P
from engine.creative import kit, shapes
from engine.geom import primitives as prim
from engine.geom.grammar import Built, Grammar, Part, hash3, hsv, normalise, register, vcolor
from engine.unique.genome import Spec

KINDS = ["snake", "turtle", "frog", "dinosaur"]
PLANS = ["trex", "stego", "sauro"]
SNAKE_PATTERNS = ["stripes", "diamonds", "gradient", "solid", "spots", "patches"]


class Reptile(Grammar):
    name = "reptile"
    required_parts = ("body",)
    spec = Spec([
        P(KINDS, "kind", w=0.0001), P(PLANS, "plan", w=1.0),
        P((0.8, 1.4), "size"), P((0.7, 1.3), "stout"), P((0.0, 1.0), "recipe_strength", w=0.4),
        P((1.5, 3.5), "coils"), P((0.22, 0.42), "coil_r"), P((0.06, 0.1), "thick"), P((0.4, 0.9), "neck_h"), P((0.0, 1.0), "tongue", w=0.4),
        P((0.8, 1.3), "dome_h"), P((0.0, 1.0), "plates", w=0.5), P((0.12, 0.22), "leg_len"), P((0.3, 0.7), "head_k"),
        P((0.5, 1.0), "bump", w=0.6), P((0.4, 1.0), "mouth", w=0.5), P((0.0, 1.0), "foot_k", w=0.4),
        P((0.3, 1.0), "tail_len", w=0.8), P((0.3, 1.0), "neck_len", w=0.8), P((3, 8), "n_plate", integer=True, w=0.5), P((0.3, 0.6), "limb_r", w=0.5),
        P(SNAKE_PATTERNS, "pattern"), P((2.0, 8.0), "pat_scale", w=0.5), P((0.3, 0.9), "pat_amount", w=0.4),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P((0.4, 1.0), "sat1", w=0.6), P((0.4, 1.0), "val1", w=0.6),
        P((0.3, 1.0), "sat2", w=0.4), P((0.5, 1.0), "val2", w=0.4),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        kind = word if word in KINDS else "dinosaur"
        r: dict = {"kind": [kind]}
        if kind == "frog":
            r.update({"hue1": P.hue([(0.22, 0.38, 4), (0.08, 0.14, 1), (0.0, 0.03, 1)], "h"), "sat1": P((0.6, 1.0), "x"), "val1": P((0.55, 1.0), "x"),
                      "pattern": ["spots", "solid", "patches"], "bump": P((0.7, 1.0), "x")})
        elif kind == "turtle":
            r.update({"hue1": P.hue([(0.2, 0.36, 3), (0.08, 0.14, 2)], "h"), "sat1": P((0.4, 0.9), "x"), "val1": P((0.4, 0.85), "x"), "dome_h": P((0.9, 1.3), "x")})
        elif kind == "snake":
            r.update({"coils": P((1.8, 3.5), "x"), "neck_h": P((0.5, 0.9), "x"), "sat1": P((0.6, 1.0), "x"), "val1": P((0.6, 1.0), "x"), "pattern": SNAKE_PATTERNS})
        else:
            r.update({"hue1": P.hue([(0.2, 0.38, 3), (0.5, 0.7, 2), (0.05, 0.12, 2), (0.75, 0.9, 1)], "h")})
        return r

    def _build(self, g: dict, word: str) -> Built:
        c1 = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "c1")
        c2 = kit.tint(hsv(g["hue2"], g["sat2"], g["val2"]), "c2")
        belly = tuple(min(1.0, c * P((0.35, 0.55), "belly.mix") + P((0.4, 0.55), "belly.lift")) for c in c1)
        return getattr(self, "_" + g["kind"])(g, c1, c2, belly, word)

    def _finish(self, out, eye_pos, er, g, word, kind) -> Built:
        out, ep, er2, eg, s = normalise(out, np.asarray(eye_pos, np.float64), er, er * P((1.9, 2.4), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": kind})

    # ── snake ────────────────────────────────────────────────────────────────
    def _snake(self, g, c1, c2, belly, word):
        thick, R0, turns = g["thick"] * g["size"], g["coil_r"] * g["size"], g["coils"]
        n = SEG_L * 3
        a = np.linspace(0, turns * TAU, n) + P((0.0, 1.0), "coil.phase") * TAU
        u = np.linspace(0, 1, n)
        R = R0 * (1.0 - P((0.1, 0.25), "coil.shrink") * u) + R0 * P((0.0, 0.06), "coil.wob") * np.sin(u * TAU * P((2.0, 4.0), "coil.wf"))
        pitch = thick * P((1.9, 2.3), "pitch")
        helix = np.stack([R * np.cos(a), thick + pitch * (a - a[0]) / TAU, R * np.sin(a)], 1)
        top = helix[-1]
        nk = SEG_M
        neck_h = g["neck_h"] * g["size"] * P((0.8, 1.1), "neck.k")
        t = np.linspace(0, 1, nk + 1)[1:]
        goal = np.array([P((-0.05, 0.05), "head.x"), top[1] + neck_h, R0 * P((0.3, 0.6), "head.z")])
        ease = np.sin(t * np.pi / 2)
        neck = np.stack([top[0] + (goal[0] - top[0]) * t, top[1] + (goal[1] - top[1]) * ease, top[2] + (goal[2] - top[2]) * t], 1)
        path = np.vstack([helix, neck])
        m_total = len(path)
        uu = np.linspace(0, 1, m_total)
        tail_u = P((0.2, 0.35), "tail.u")
        rad = thick * np.where(uu < tail_u, P((0.08, 0.15), "tail.tip") + (1 - P((0.08, 0.15), "tail.tip2")) * (uu / tail_u) ** P((0.8, 1.4), "tail.pow"), 1.0)
        rad = rad * np.where(uu > 1 - P((0.08, 0.12), "neck.u"), P((0.85, 0.95), "neck.k2"), 1.0)
        body = prim.tube(path, rad, SEG_S)
        d = ((body.pos[:, None, :].astype(np.float64) - path[None, :, :]) ** 2).sum(-1)
        idx = d.argmin(1) / (m_total - 1)
        pat, sc, amt = g["pattern"], g["pat_scale"], g["pat_amount"]
        seed = P((1, 9999), "sn.seed", integer=True)
        band_w, dia_cut = P((0.3, 0.5), "sn.bw"), P((0.45, 0.6), "sn.dc")
        a1, a2, ab = np.array(c1), np.array(c2), np.array(belly)

        def colour(pos, nrm):
            rgb = np.tile(a1, (len(pos), 1))
            ph = idx * sc * turns
            if pat == "stripes":
                rgb = np.where((np.sin(ph * TAU) > 1 - band_w * 2 * amt)[:, None], a2, rgb)
            elif pat == "diamonds":
                q = (np.abs(np.sin(ph * np.pi)) + np.abs(nrm[:, 0]) * P((0.4, 0.8), "sn.dk")) < dia_cut * amt * 2
                rgb = np.where(q[:, None], a2, rgb)
            elif pat == "gradient":
                rgb = rgb * (1 - idx[:, None] * amt) + a2 * (idx[:, None] * amt)
            elif pat == "spots":
                rgb = np.where(((hash3(np.floor(np.stack([ph, idx * 0, idx * 0], 1)), seed) > 0.5) & (np.abs(nrm[:, 1]) > P((0.264, 0.336), "k106c122")))[:, None], a2, rgb)
            m = np.clip(-nrm[:, 1] * 2.0 - P((0.2, 0.5), "sn.belly"), 0, 1)[:, None]
            return rgb * (1 - m) + ab * m
        vcolor(body, colour)
        out = [Part(body, kit.glossy("body.mat") if P.flag("sn.gloss") else kit.matte("body.mat"), "body")]
        hl = thick * P((2.4, 3.2), "head.l") * g["head_k"] * 2
        hw, hh = thick * P((1.9, 2.5), "head.w"), thick * P((1.5, 1.9), "head.h")
        head_c = goal + np.array([0.0, thick * P((0.0, 0.3), "head.up"), hl * P((0.3, 0.45), "head.fwd")])
        out.append(Part(shapes.ell(head_c, (hw, hh, hl / 2), c1, "head", e=(P((0.8, 1.0), "head.e"), P((0.8, 1.0), "head.e2")), rot=(P((5.0, 20.0), "head.pitch"), 0, 0)), kit.matte("head.mat"), "head"))
        if g["tongue"] > P((0.3, 0.5), "tongue.gate"):
            tc = (P((0.8, 1.0), "tg.r"), P((0.05, 0.2), "tg.g"), P((0.1, 0.3), "tg.b"))
            tip = head_c + np.array([0.0, -hh * P((0.2, 0.4), "tg.y"), hl * P((0.5, 0.6), "tg.z")])
            tl = thick * P((1.2, 2.0), "tg.len")
            out.append(Part(shapes.limb(tip, tip + [0, 0, tl * P((0.528, 0.672), "k119c63")], thick * P((0.1, 0.16), "tg.r0"), thick * P((0.08, 0.12), "tg.r1"), tc, "tongue"), kit.matte("tg.mat"), "tongue"))
            for sgn in (-1.0, 1.0):
                out.append(Part(shapes.limb(tip + [0, 0, tl * P((0.484, 0.616), "k121c62")], tip + [sgn * tl * P((0.25, 0.4), "tg.fx"), 0, tl], thick * P((0.07, 0.1), "tg.f0"), thick * P((0.03, 0.05), "tg.f1"), tc, "fork"),
                                kit.matte("fork.mat"), "tongue"))
        er = hw * P((0.4, 0.5), "eye.k") * g["eye_scale"]
        return self._finish(out, head_c + np.array([0.0, hh * P((0.35, 0.55), "eye.up"), hl / 2 * P((0.3, 0.45), "eye.out")]), er, g, word, "snake")

    # ── turtle ───────────────────────────────────────────────────────────────
    def _turtle(self, g, c1, c2, belly, word):
        s = g["size"]
        sw, sl, sh = P((0.5, 0.65), "shell.w") * s * g["stout"], P((0.6, 0.8), "shell.l") * s, P((0.28, 0.4), "shell.h") * s * g["dome_h"]
        lift = g["leg_len"] * P((0.8, 1.0), "lift.k")
        shell_c = np.array([0.0, lift + sh * P((0.4, 0.6), "shell.y"), 0.0])
        shell = prim.superellipsoid(1, 1, 1, P((0.7, 1.0), "shell.e1"), P((0.8, 1.0), "shell.e2"), RING_L, SEG_L)
        shell = kit.put(shell, shell_c, (0, 0, 0), (sw, sh, sl), "shell", P((0.0, 1.0), "shell.jam"))
        seed = P((1, 9999), "tt.seed", integer=True)
        plate = P((3.0, 6.0), "tt.plate")
        a1, a2, rim = np.array(c1), np.array(c2), np.array(tuple(P((0.4, 0.65), "tt.rim") * x for x in c1))

        def shell_col(pos, nrm):
            q = pos[:, [0, 2]] * plate / max(s, EPS)
            cell = np.floor(q)
            loc = q - cell - 0.5
            edge = np.minimum(np.abs(loc[:, 0]), np.abs(loc[:, 1])) > P((0.352, 0.448), "k142c70") - P((0.0, 0.06), "tt.edge")
            h = hash3(np.stack([cell[:, 0], cell[:, 1], np.zeros(len(cell))], 1), seed)
            base = np.where((h > 0.5)[:, None], a1, a1 * P((0.85, 0.95), "tt.shade") + a2 * P((0.05, 0.15), "tt.mixc"))
            return np.where(edge[:, None], rim, base)
        vcolor(shell, shell_col)
        out = [Part(shell, kit.glossy("shell.mat"), "body"),
               Part(shapes.ell((0, lift + sh * P((0.0, 0.15), "rim.y"), 0), (sw * P((1.0, 1.08), "rim.w"), sh * P((0.12, 0.2), "rim.h"), sl * P((1.0, 1.08), "rim.l")), rim, "rim", e=(P((0.6, 0.9), "rim.e"), 1.0)), kit.matte("rim.mat"), "shell_rim")]
        skin = c2 if P.flag("tt.skin") else belly
        skin = tuple(min(1.0, P((0.396, 0.504), "k150c30") * x + P((0.308, 0.392), "k150c41")) if sum(skin) > 2.0 else x for x in skin)
        neck_l = sl * P((0.25, 0.4), "neck.l") * g["neck_len"] * 2
        hs = sw * P((0.4, 0.55), "head.r") * g["head_k"] * 2
        head_c = np.array([0.0, lift + sh * P((0.45, 0.75), "head.y"), sl + hs * P((0.15, 0.4), "head.z") * 0 + neck_l * P((0.0, 0.3), "head.fwd")])
        out.append(Part(shapes.limb(np.array([0.0, lift + sh * P((0.352, 0.448), "k154c63"), sl * P((0.704, 0.896), "k154c73")]), head_c, hs * P((0.55, 0.7), "neck.r"), hs * P((0.45, 0.6), "neck.r2"), skin, "neck"), kit.matte("neck.mat"), "neck"))
        out.append(Part(shapes.ell(head_c, (hs * P((0.8, 1.0), "head.w"), hs * P((0.7, 0.95), "head.h"), hs * P((0.9, 1.2), "head.l")), skin, "head"), kit.matte("head.mat"), "head"))
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                lc = np.array([sx * sw * P((0.62, 0.8), "leg.x"), lift * P((0.45, 0.6), "leg.y"), sz * sl * P((0.5, 0.65), "leg.z")])
                out.append(Part(shapes.ell(lc, (g["limb_r"] * s * P((0.28, 0.38), "leg.rx"), lift * P((0.55, 0.7), "leg.h"), g["limb_r"] * s * P((0.3, 0.42), "leg.rz")), skin, "leg"), kit.matte("leg.mat"), "leg"))
                out.append(Part(shapes.ell(lc * np.array([P((0.924, 1.176), "k160c58"), 0.0, 1.0]) + [0, P((0.01, 0.03), "ft.y"), sz * g["limb_r"] * s * P((0.0, 0.12), "ft.z")],
                                           (g["limb_r"] * s * P((0.34, 0.44), "ft.w"), P((0.025, 0.04), "ft.h"), g["limb_r"] * s * P((0.4, 0.55), "ft.l")), skin, "foot"), kit.matte("foot.mat"), "foot"))
        out.append(Part(shapes.cone_at((0, lift + sh * P((0.2, 0.4), "tail.y"), -sl * P((0.9, 1.0), "tail.z")), s * P((0.04, 0.07), "tail.r"), s * P((0.15, 0.25), "tail.l"), skin, "tail", rot=(-QUARTER_TURN * P((0.6, 0.9), "tail.rot"), 0, 0)),
                        kit.matte("tail.mat"), "tail"))
        er = hs * P((0.22, 0.3), "eye.k") * g["eye_scale"]
        return self._finish(out, head_c + np.array([0.0, hs * P((0.2, 0.35), "eye.up"), hs * P((0.7, 0.85), "eye.out")]), er, g, word, "turtle")

    # ── frog ─────────────────────────────────────────────────────────────────
    def _frog(self, g, c1, c2, belly, word):
        s = g["size"]
        bw, bh, bl = P((0.7, 0.9), "b.w") * s * g["stout"], P((0.42, 0.58), "b.h") * s, P((0.6, 0.8), "b.l") * s
        leg = g["leg_len"] * P((0.8, 1.1), "lift.k")
        body_c = np.array([0.0, leg + bh / 2, 0.0])
        body = shapes.ell(body_c, (bw / 2, bh / 2, bl / 2), c1, "body", e=(P((0.7, 1.0), "b.e"), P((0.8, 1.0), "b.e2")))
        vcolor(body, shapes.pattern(g["pattern"] if g["pattern"] in ("spots", "patches", "gradient", "stripes") else "solid", c1, c2, g["pat_scale"], g["pat_amount"], leg + bh, "frogpat"))
        # lighter throat / belly
        out = [Part(body, kit.matte("body.mat"), "body"),
               Part(shapes.ell(body_c + [0, -bh * P((0.18, 0.28), "belly.y"), bl * P((0.05, 0.12), "belly.z")], (bw * P((0.34, 0.42), "belly.w"), bh * P((0.3, 0.38), "belly.h"), bl * P((0.4, 0.46), "belly.l")), belly, "belly"),
                    kit.matte("belly.mat"), "belly")]
        # head hump + eye bumps
        hs = bh * P((0.8, 1.0), "head.k")
        head_c = body_c + np.array([0.0, bh * P((0.0, 0.1), "head.y"), bl * P((0.28, 0.36), "head.z")])
        out.append(Part(shapes.ell(head_c, (bw * P((0.42, 0.5), "head.w"), hs * P((0.38, 0.48), "head.h"), bl * P((0.28, 0.36), "head.l")), c1, "head"), kit.matte("head.mat"), "head"))
        br = bh * P((0.2, 0.28), "bump.r") * (P((0.528, 0.672), "k183c46") + g["bump"])
        by, bz, bx = head_c[1] + hs * P((0.3, 0.4), "bump.y"), head_c[2] + bl * P((0.0, 0.08), "bump.z"), bw * P((0.2, 0.28), "bump.x")
        for sgn in (-1.0, 1.0):
            out.append(Part(shapes.blob((sgn * bx, by, bz), br, c1, "bump"), kit.matte("bump.mat"), "bump"))
        # wide mouth line
        mouth_rgb = (P((0.15, 0.3), "mo.r"), P((0.04, 0.1), "mo.g"), P((0.05, 0.12), "mo.b"))
        out.append(Part(shapes.ell(head_c + [0, -hs * P((0.12, 0.2), "mo.y"), bl * P((0.22, 0.28), "mo.z")], (bw * P((0.4, 0.48), "mo.w") * g["mouth"] * P((1.056, 1.344), "k189c153"), P((0.012, 0.02), "mo.h"), bl * P((0.06, 0.1), "mo.d")), mouth_rgb, "mouth"),
                        kit.matte("mouth.mat"), "mouth"))
        # hind legs folded: thigh, shin, large webbed foot; front legs short
        for sgn in (-1.0, 1.0):
            hip = np.array([sgn * bw * P((0.42, 0.5), "hip.x"), leg + bh * P((0.35, 0.5), "hip.y"), -bl * P((0.18, 0.28), "hip.z")])
            knee = hip + np.array([sgn * bw * P((0.2, 0.3), "knee.x"), bh * P((0.1, 0.3), "knee.y"), bl * P((0.22, 0.34), "knee.z")])
            foot = np.array([sgn * bw * P((0.55, 0.7), "foot.x"), P((0.02, 0.04), "foot.y"), bl * P((0.15, 0.3), "foot.z")])
            out.append(Part(shapes.ell(hip + (knee - hip) / 2, (bh * P((0.2, 0.28), "th.r"), bh * P((0.28, 0.38), "th.l"), bh * P((0.2, 0.28), "th.r2")), c1, "thigh", rot=(0, 0, sgn * P((20.0, 40.0), "th.rot"))), kit.matte("th.mat"), "leg"))
            out.append(Part(shapes.limb(knee, foot + [0, P((0.02, 0.05), "sh.y"), 0], bh * P((0.1, 0.14), "sh.r0"), bh * P((0.07, 0.1), "sh.r1"), c1, "shin"), kit.matte("sh.mat"), "leg"))
            out.append(Part(shapes.ell(foot + [0, 0, bl * P((0.1, 0.16), "fw.z")], (bw * P((0.14, 0.2), "fw.w"), P((0.015, 0.025), "fw.h"), bl * P((0.16, 0.24), "fw.l")), c2, "foot"), kit.matte("foot.mat"), "foot"))
            fh = np.array([sgn * bw * P((0.3, 0.4), "fh.x"), leg, bl * P((0.28, 0.36), "fh.z")])
            out.append(Part(shapes.limb(fh + [0, bh * P((0.3, 0.4), "fl.up"), 0], fh, bh * P((0.09, 0.12), "fl.r0"), bh * P((0.07, 0.1), "fl.r1"), c1, "arm"), kit.matte("arm.mat"), "leg"))
            out.append(Part(shapes.ell(fh + [0, P((0.01, 0.02), "fl.y"), bl * P((0.02, 0.06), "fl.z")], (bw * P((0.07, 0.1), "fp.w"), P((0.012, 0.02), "fp.h"), bl * P((0.07, 0.1), "fp.l")), c2, "hand"), kit.matte("hand.mat"), "foot"))
        er = br * P((0.62, 0.75), "eye.k") * g["eye_scale"]
        return self._finish(out, np.array([0.0, by + br * P((0.15, 0.3), "eye.up"), bz + br * P((0.4, 0.55), "eye.out")]), er, g, word, "frog")

    # ── dinosaur ─────────────────────────────────────────────────────────────
    def _dinosaur(self, g, c1, c2, belly, word):
        plan, s = g["plan"], g["size"]
        quad = plan != "trex"
        leg = g["leg_len"] * P((1.2, 1.6), "lift.k") * (P((0.704, 0.896), "k209c56") if quad else P((1.056, 1.344), "k209c73") * (P((1.35, 1.7), "trex.leg") if plan == "trex" else 1.0))
        bl, bh, bw = P((0.9, 1.1), "b.l") * s, P((0.5, 0.65), "b.h") * s * g["stout"], P((0.4, 0.55), "b.w") * s
        if plan == "trex":                                       # the t-rex is a big upright animal, not a long low one
            bh, bw = bh * P((1.2, 1.4), "trex.bh"), bw * P((1.15, 1.3), "trex.bw")
        pitch = 0.0 if quad else P((8.0, 22.0), "b.pitch")
        body_c = np.array([0.0, leg + bh / 2, 0.0])
        body = shapes.ell(body_c, (bw / 2, bh / 2, bl / 2), c1, "body", e=(P((0.8, 1.0), "b.e"), 1.0), rot=(-pitch, 0, 0))
        vcolor(body, shapes.pattern(g["pattern"] if g["pattern"] in ("stripes", "spots", "gradient", "patches") else "solid", c1, c2, g["pat_scale"], g["pat_amount"], leg + bh, "dinopat"))
        out = [Part(body, kit.matte("body.mat"), "body")]
        out.append(Part(shapes.ell(body_c + [0, -bh * P((0.25, 0.32), "belly.y"), bl * P((0.02, 0.08), "belly.z")], (bw * P((0.34, 0.42), "belly.w"), bh * P((0.28, 0.34), "belly.h"), bl * P((0.36, 0.44), "belly.l")), belly, "belly", rot=(-pitch, 0, 0)),
                        kit.matte("belly.mat"), "belly"))
        # neck + head
        nl = (bl * P((0.55, 0.75), "neck.k") * (1.0 + P((0.9, 1.3), "k219c54") * g["neck_len"]) if plan == "sauro" else bl * P((0.2, 0.32), "neck.k2"))
        base = body_c + np.array([0.0, bh * P((0.2, 0.3), "neck.y"), bl * P((0.4, 0.46), "neck.z")])
        rise = nl * (P((0.75, 0.95), "neck.rise") if plan == "sauro" else P((0.3, 0.6), "neck.rise2"))
        tip = base + np.array([0.0, rise, nl * (P((0.25, 0.4), "neck.fwd") if plan == "sauro" else P((0.5, 0.8), "neck.fwd2"))])
        mid = (base + tip) / 2 + np.array([0.0, nl * P((0.0, 0.1), "neck.arch"), 0.0])
        out.append(Part(shapes.chain(np.array([base - [0, 0, bl * P((0.1056, 0.1344), "k224c66")], base, mid, tip]), bw * P((0.35, 0.45), "neck.r0"), bw * P((0.18, 0.26), "neck.r1"), c1, "neck", seg=SEG_M), kit.matte("neck.mat"), "neck"))
        hl = bl * P((0.28, 0.4), "head.l") * (P((1.144, 1.456), "k225c46") if plan == "trex" else P((0.704, 0.896), "k225c73")) * g["head_k"] * P((1.408, 1.792), "k225c94")
        hh, hw = hl * P((0.45, 0.6), "head.h") * (P((1.056, 1.344), "k226c50") if plan == "trex" else P((0.792, 1.008), "k226c77")), bw * P((0.4, 0.55), "head.w") * (P((1.056, 1.344), "k226c116") if plan == "trex" else P((0.704, 0.896), "k226c143"))
        head_c = tip + np.array([0.0, 0.0, hl * P((0.3, 0.42), "head.fwd")])
        out.append(Part(shapes.ell(head_c, (hw, hh, hl / 2), c1, "head", e=(P((0.8, 1.0), "head.e"), 1.0)), kit.matte("head.mat"), "head"))
        out.append(Part(shapes.ell(head_c + [0, -hh * P((0.35, 0.5), "jaw.y"), hl * P((0.0, 0.05), "jaw.z")], (hw * P((0.8, 0.95), "jaw.w"), hh * P((0.3, 0.42), "jaw.h"), hl / 2 * P((0.9, 1.0), "jaw.l")), belly, "jaw"), kit.matte("jaw.mat"), "jaw"))
        if plan == "trex":
            n_teeth = P((4, 7), "teeth.n", integer=True)
            for i in range(n_teeth):
                for sgn in (-1.0, 1.0):
                    z = head_c[2] + hl / 2 * (P((0.088, 0.112), "k233c46") + P((0.704, 0.896), "k233c52") * i / max(n_teeth - 1, 1))
                    out.append(Part(shapes.cone_at((sgn * hw * P((0.55, 0.7), "tooth.x"), head_c[1] - hh * P((0.2, 0.3), "tooth.y"), z), hw * P((0.06, 0.09), "tooth.r"), hh * P((0.2, 0.32), "tooth.h"),
                                                   (P((0.92, 1.0), "tooth.c"),) * 3, "tooth", rot=(HALF_TURN, 0, 0)), kit.matte("tooth.mat"), "tooth"))
        # tail: heavy, tapering, slightly lifted
        tl = bl * (P((0.5, 0.7), "k237c19") + P((0.5, 0.8), "k237c25") * g["tail_len"]) * P((0.8, 1.0), "tail.k") * (P((0.55, 0.7), "trex.tail") if plan == "trex" else 1.0)
        root = body_c + np.array([0.0, -bh * P((0.0, 0.1), "tail.y0"), -bl * P((0.4, 0.46), "tail.z0")])
        tail = np.array([root, root + [0, bh * P((-0.1, 0.1), "tail.a"), -tl * P((0.2904, 0.3696), "k239c79")], root + [P((-0.1, 0.1), "tail.sx") * tl, bh * P((-0.05, 0.25), "tail.b"), -tl * P((0.5808, 0.7392), "k239c165")],
                         root + [P((-0.15, 0.15), "tail.ex") * tl, bh * P((0.0, 0.4), "tail.c"), -tl]])
        out.append(Part(shapes.chain(tail, bw * P((0.4, 0.5), "tail.r0"), bw * P((0.03, 0.06), "tail.r1"), c1, "tail", seg=SEG_M), kit.matte("tail.mat"), "tail"))
        # legs (2 or 4) with feet
        pairs = [(-1.0, -1.0), (1.0, -1.0)] + ([(-1.0, 1.0), (1.0, 1.0)] if quad else [])
        for sx, sz in pairs:
            big = sz < 0 or not quad
            lz = (-bl * P((0.18, 0.28), "leg.z0")) if not quad else sz * bl * P((0.26, 0.34), "leg.z")
            hip = np.array([sx * bw * P((0.42, 0.52), "leg.x"), leg + bh * P((0.25, 0.4), "leg.hy"), lz])
            ft = np.array([sx * bw * P((0.42, 0.55), "foot.x"), P((0.02, 0.03), "foot.y"), lz + bl * P((0.02, 0.1), "foot.dz")])
            out.append(Part(shapes.limb(hip, ft + [0, P((0.03, 0.06), "leg.sink"), 0], bw * P((0.26, 0.34), "leg.r0") * (P((1.056, 1.344), "k251c121") if big else 1.0), bw * P((0.16, 0.22), "leg.r1"), c1, "leg", bow=P((-0.1, 0.1), "leg.bow")), kit.matte("leg.mat"), "leg"))
            out.append(Part(shapes.ell(ft + [0, 0, bl * P((0.05, 0.1), "foot.z")], (bw * P((0.2, 0.28), "foot.w"), P((0.02, 0.035), "foot.h"), bl * P((0.1, 0.16), "foot.l")), c2, "foot"), kit.matte("foot.mat"), "foot"))
        if plan == "trex":                                   # tiny arms
            for sgn in (-1.0, 1.0):
                sh = body_c + np.array([sgn * bw * P((0.42, 0.5), "arm.x"), bh * P((0.0, 0.1), "arm.y"), bl * P((0.32, 0.4), "arm.z")])
                out.append(Part(shapes.limb(sh, sh + [sgn * bw * P((0.088, 0.112), "k256c65"), -bh * P((0.2, 0.3), "arm.l"), bl * P((0.08, 0.14), "arm.f")], bw * P((0.1, 0.14), "arm.r0"), bw * P((0.07, 0.1), "arm.r1"), c1, "arm"), kit.matte("arm.mat"), "arm"))
        if plan == "stego":                                  # back plates + tail spikes
            n = g["n_plate"]
            for i in range(n):
                f = i / max(n - 1, 1)
                at = body_c + np.array([0.0, bh * P((0.45, 0.52), "plate.y") + bh * P((0.088, 0.112), "k261c84") * np.sin(f * np.pi), bl * (P((0.308, 0.392), "k261c115") - P((0.616, 0.784), "k261c122") * f)])
                ph = bh * P((0.35, 0.6), "plate.h") * (P((0.484, 0.616), "k262c55") + P((0.396, 0.504), "k262c62") * np.sin(f * np.pi))
                out.append(Part(shapes.ell(at + [0, ph / 2, 0], (P((0.02, 0.035), "plate.t"), ph / 2, bl * P((0.07, 0.1), "plate.w")), c2, "plate", rot=(0, 0, (i % 2) * P((-10.0, 10.0), "plate.lean"))), kit.matte("plate.mat"), "plate"))
            for sgn in (-1.0, 1.0):
                out.append(Part(shapes.cone_at(tail[-1] * np.array([1, 1, P((0.748, 0.952), "k265c74")]) + [sgn * bw * P((0.0704, 0.0896), "k265c95"), bh * P((0.088, 0.112), "k265c106"), 0], bw * P((0.05, 0.08), "spike.r"), bh * P((0.35, 0.5), "spike.h"), (P((0.85, 0.95), "spike.c"),) * 3, "spike",
                                               rot=(-QUARTER_TURN * P((0.5, 0.8), "spike.rot"), 0, sgn * P((5.0, 20.0), "spike.splay"))), kit.matte("spike.mat"), "spike"))
        er = hh * P((0.45, 0.6), "eye.k") * g["eye_scale"]
        return self._finish(out, head_c + np.array([0.0, hh * P((0.25, 0.45), "eye.up"), hl / 2 * P((0.35, 0.5), "eye.out")]), er, g, word, "dinosaur")


register(Reptile())
__all__ = ["Reptile", "KINDS", "RING_L"]
