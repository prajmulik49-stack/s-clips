"""object_box: quilt, zipper, x-ray, nose (spec v3 section 3) - flat-ish things built from boxes and tubes, each with a face.

Identity per kind. quilt: a GRID of puffy coloured patches with stitched gaps between them and a binding border.
zipper: two cloth tapes with interlocking teeth that are closed below the slider and open in a V above it; a slider with a pull tab.
x-ray: a dark film panel inside a bright light-box frame showing glowing bones (a rib cage with a spine, or a hand).
nose: a face patch with a big nose: a bridge widening into a rounded tip, side wings and TWO dark nostrils.
"""
from __future__ import annotations

import numpy as np

from engine.core.consts import SEG_S
from engine.core.params import P
from engine.creative import kit, shapes
from engine.geom.grammar import Built, Grammar, Part, hsv, normalise, register
from engine.geom.material import Material
from engine.geom.mesh import merge
from engine.unique.genome import Spec

KINDS = ["quilt", "zipper", "xray", "nose"]


def _kind(word: str) -> str:
    w = word.replace("-", "").replace(" ", "")
    return w if w in KINDS else "quilt"


class ObjectBox(Grammar):
    name = "object_box"
    required_parts = ("body",)
    spec = Spec([
        P(KINDS, "kind", w=0.0001),
        P((0.8, 1.2), "h"), P((0.7, 1.1), "w"), P((0.05, 0.1), "depth", w=0.5), P((0.0, 1.0), "roundness", w=0.4), P((0.0, 1.0), "tilt", w=0.4),
        P((3, 6), "cols", integer=True), P((3, 6), "rows", integer=True), P((0.0, 1.0), "puff", w=0.5), P((0.85, 0.97), "gap", w=0.4),
        P((6, 12), "teeth", integer=True, w=0.5), P((0.0, 1.0), "open", w=0.6), P((0.0, 1.0), "tab", w=0.4),
        P(["ribs", "hand", "ribs"], "content", w=0.8), P((4, 7), "n_rib", integer=True, w=0.5), P((7, 11), "n_vert", integer=True, w=0.4),
        P((0.5, 1.0), "tip", w=0.6), P((0.0, 1.0), "wing", w=0.5), P((0.0, 1.0), "nostril", w=0.5), P((0.0, 1.0), "freckles", w=0.3),
        P.hue([(0.0, 1.0)], "hue1"), P.hue([(0.0, 1.0)], "hue2"), P.hue([(0.0, 1.0)], "hue3"), P((0.4, 1.0), "sat1", w=0.5), P((0.6, 1.0), "val1", w=0.5),
        P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((0.55, 0.85), "eye_y", w=0.4), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        kind = _kind(word)
        r: dict = {"kind": [kind]}
        if kind == "nose":
            r.update({"hue1": P.hue([(0.02, 0.06, 2), (0.06, 0.1, 3)], "h"), "sat1": P((0.25, 0.6), "x"), "val1": P((0.5, 0.95), "x"), "tip": P((0.6, 1.0), "x"), "nostril": P((0.5, 1.0), "x")})
        elif kind == "xray":
            r.update({"depth": P((0.05, 0.08), "x")})
        elif kind == "zipper":
            r.update({"teeth": P((8, 12), "x", integer=True), "h": P((0.9, 1.2), "x"), "w": P((0.6, 0.85), "x")})
        else:
            r.update({"cols": P((4, 6), "x", integer=True), "rows": P((4, 6), "x", integer=True), "puff": P((0.4, 1.0), "x")})
        return r

    def _build(self, g: dict, word: str) -> Built:
        return getattr(self, "_" + g["kind"])(g, word)

    def _done(self, out, eye_pos, er, g, word, kind) -> Built:
        out, ep, er2, eg, s = normalise(out, np.asarray(eye_pos, np.float64), er, er * P((2.1, 2.5), "eye.gapk") * g["eye_gap"])
        return Built(out, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "kind": kind})

    # ── quilt ────────────────────────────────────────────────────────────────
    def _quilt(self, g, word):
        W, H, D = g["w"], g["h"], g["depth"] * P((1.2, 1.8), "d.k")
        nc, nr = int(g["cols"]), int(g["rows"])
        base = g["hue1"]
        palette = [kit.tint(hsv(base + P((-0.5, 0.5), f"pal{i}.h"), P((0.4, 0.95), f"pal{i}.s"), P((0.65, 1.0), f"pal{i}.v")), f"pal{i}") for i in range(P((3, 5), "pal.n", integer=True))]
        pw, ph = W / nc, H / nr
        patches = []
        for i in range(nc):
            for j in range(nr):
                col = palette[int(P((0, len(palette) - 1), "patch.pick", integer=True))]
                pos = (-W / 2 + pw * (i + 0.5), ph * (j + 0.5), 0.0)
                patches.append(shapes.box(pos, (pw * g["gap"], ph * g["gap"], D * (P((0.528, 0.672), "k74c83") + P((0.704, 0.896), "k74c89") * g["puff"]) * P((0.85, 1.15), "patch.d")), col, "patch", rnd=P((0.45, 0.8), "patch.r") * (P((0.528, 0.672), "k74c184") + P((0.352, 0.448), "k74c190") * g["puff"])))
        out = [Part(merge(patches), kit.matte("patch.mat"), "body")]
        # backing cloth + binding border
        out.append(Part(shapes.box((0, H / 2, -D * P((0.3, 0.5), "back.z")), (W * P((1.0, 1.03), "back.w"), H * P((1.0, 1.03), "back.h"), D * P((0.4, 0.7), "back.d")), palette[0], "backing", rnd=P((0.1, 0.3), "back.r")), kit.matte("back.mat"), "backing"))
        bind = kit.tint(hsv(g["hue2"], P((0.4, 0.9), "bind.s"), P((0.45, 0.9), "bind.v")), "bind")
        bt = min(pw, ph) * P((0.12, 0.2), "bind.t")
        for pos, size in (((0, bt / 2, 0), (W + 2 * bt, bt, D * P((0.968, 1.232), "k80c64"))), ((0, H - bt / 2, 0), (W + 2 * bt, bt, D * P((0.968, 1.232), "k80c113"))), ((-W / 2, H / 2, 0), (bt, H, D * P((0.968, 1.232), "k80c153"))), ((W / 2, H / 2, 0), (bt, H, D * P((0.968, 1.232), "k80c192")))):
            out.append(Part(shapes.box(pos, size, bind, "binding", rnd=P((0.4, 0.7), "bind.r")), kit.matte("bind.mat"), "binding"))
        tilt = -g["tilt"] * P((8.0, 18.0), "tilt.deg")
        from engine.geom.mesh import transform
        from engine.geom.xform import rot
        m = rot("x", tilt)
        out = [Part(transform(p.mesh, m), p.material, p.name) for p in out]
        er = min(pw, ph) * P((0.28, 0.4), "eye.k") * g["eye_scale"]
        eyepos = np.array([0.0, H * g["eye_y"], D * P((0.8, 1.1), "eye.z") + er * P((0.1, 0.3), "eye.out")])
        eyepos = (m @ np.append(eyepos, 1.0))[:3]
        return self._done(out, eyepos, er, g, word, "quilt")

    # ── zipper ───────────────────────────────────────────────────────────────
    def _zipper(self, g, word):
        H, W = g["h"], g["w"]
        tape_c = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "tape")
        tooth_c = kit.tint(hsv(g["hue2"], P((0.0, 0.5), "tooth.s"), P((0.7, 1.0), "tooth.v")), "tooth")
        n = int(g["teeth"])
        slider_y = H * P((0.55, 0.7), "slider.y")
        open_a = g["open"] * P((6.0, 12.0), "open.deg") + P((5.0, 9.0), "open.min")
        tw = W * P((0.16, 0.22), "tape.w")
        td = g["depth"] * P((0.6, 0.9), "tape.d")
        out: list[Part] = []
        tooth_meshes, tape_meshes = [], []
        pitch = H / (n * 2 + 2)
        for sgn in (-1.0, 1.0):
            # lower part: closed (tapes meet at the centre); upper part: tapes diverge in a V from the slider
            for seg, (y0, y1, ang) in enumerate(((0.0, slider_y, 0.0), (slider_y, H, open_a))):
                length = y1 - y0
                a = np.radians(ang) * sgn
                cx = sgn * (tw / 2 + P((0.0, 0.01), "tape.gap")) if seg == 0 else sgn * (tw / 2) + np.sin(a) * length / 2
                tape_meshes.append(shapes.box((cx, (y0 + y1) / 2, 0.0), (tw, length * P((0.99, 1.0), "tape.len"), td), tape_c, "tape", rnd=P((0.2, 0.4), "tape.r"), rot=(0, 0, -np.degrees(a))))
                k = max(int(length / pitch / 2), 1)
                for t in range(k):
                    yy = y0 + (t + 0.5) * length / k
                    ox = sgn * (tw * P((0.55, 0.7), "tooth.x") + P((0.0, 0.006), "tooth.j")) * 1.0 + (np.sin(a) * (yy - y0) if seg else 0.0)
                    off = pitch * 0.5 * (1 if (sgn > 0) else -1) * (1 if seg == 0 else 0)
                    tooth_meshes.append(shapes.box((ox * P((0.9, 1.0), "tooth.xs"), yy + off, 0.0), (tw * P((0.34, 0.46), "tooth.w"), pitch * P((0.6, 0.9), "tooth.h"), td * P((1.4, 1.9), "tooth.d")), tooth_c, "tooth", rnd=P((0.3, 0.5), "tooth.r")))
        out.append(Part(merge(tape_meshes), kit.matte("tape.mat"), "body"))
        out.append(Part(merge(tooth_meshes), kit.metal("tooth.mat"), "teeth"))
        sw, sh = tw * P((1.6, 2.0), "sl.w"), H * P((0.1, 0.14), "sl.h")
        out.append(Part(shapes.box((0, slider_y + sh * P((0.176, 0.224), "k121c55"), 0), (sw, sh, td * P((2.4, 3.2), "sl.d")), tooth_c, "slider", rnd=P((0.35, 0.55), "sl.r")), kit.metal("sl.mat"), "slider"))
        ring_c = np.array([0.0, slider_y - sh * P((0.6, 0.9), "tab.y"), td * P((1.4, 1.9), "tab.z")])
        out.append(Part(shapes.box(ring_c, (sw * P((0.5, 0.7), "tab.w"), sh * P((1.0, 1.4), "tab.h"), td * P((0.4, 0.6), "tab.d")), tooth_c, "pull", rnd=P((0.5, 0.8), "tab.r")), kit.metal("tab.mat"), "pull"))
        out.append(Part(shapes.box((0, tw * P((0.264, 0.336), "k124c44"), 0), (tw * P((2.6, 3.4), "stop.w"), tw * P((0.5, 0.8), "stop.h"), td * P((1.5, 2.0), "stop.d")), tooth_c, "stop", rnd=P((0.3, 0.5), "stop.r")), kit.metal("stop.mat"), "stop"))
        er = sw * P((0.18, 0.26), "eye.k") * g["eye_scale"]
        return self._done(out, np.array([0.0, slider_y + sh * P((0.3, 0.5), "eye.y"), td * P((1.3, 1.7), "eye.z") + er * P((0.2, 0.5), "eye.out")]), er, g, word, "zipper")

    # ── x-ray ────────────────────────────────────────────────────────────────
    def _xray(self, g, word):
        H, W, D = g["h"], g["w"], g["depth"]
        film = (P((0.02, 0.05), "film.r"), P((0.05, 0.1), "film.g"), P((0.12, 0.22), "film.b"))
        frame_c = (P((0.85, 0.95), "fr.r"), P((0.9, 0.98), "fr.g"), P((0.95, 1.0), "fr.b"))
        bone = tuple(kit.tint((P((0.7, 0.85), "bn.r"), P((0.85, 0.95), "bn.g"), P((0.95, 1.0), "bn.b")), "bone"))
        fmat = Material(tint=(1, 1, 1), spec=P((0.3, 0.6), "fm.spec"), shin=P((20.0, 50.0), "fm.shin"), rim=0.0, emit=P((0.5, 0.8), "fm.emit"))
        bmat = Material(tint=(1, 1, 1), spec=P((0.3, 0.6), "bm.spec"), shin=P((20.0, 60.0), "bm.shin"), rim=P((0.1, 0.3), "bm.rim"), emit=P((0.35, 0.6), "bm.emit"))
        out = [Part(shapes.box((0, H / 2, 0), (W, H, D), film, "film", rnd=P((0.15, 0.3), "film.rnd")), kit.matte("film.mat"), "body")]
        bt = W * P((0.05, 0.08), "fr.t")
        for pos, size in (((0, bt / 2, 0), (W + bt, bt, D * P((1.232, 1.568), "k138c60"))), ((0, H - bt / 2, 0), (W + bt, bt, D * P((1.232, 1.568), "k138c105"))), ((-W / 2, H / 2, 0), (bt, H, D * P((1.232, 1.568), "k138c145"))), ((W / 2, H / 2, 0), (bt, H, D * P((1.232, 1.568), "k138c184")))):
            out.append(Part(shapes.box(pos, size, frame_c, "frame", rnd=P((0.3, 0.5), "fr.r2")), fmat, "frame"))
        z = D / 2 + P((0.004, 0.012), "bone.z")
        bones = []
        if g["content"] == "ribs":
            nv = int(g["n_vert"])
            top, bot = H * P((0.2, 0.3), "sp.bot"), H * P((0.86, 0.92), "sp.top")
            for i in range(nv):
                y = bot + (top - bot) * i / max(nv - 1, 1)
                bones.append(shapes.box((0, y, z), (W * P((0.07, 0.1), "vt.w"), (bot - top) / nv * P((0.7, 0.85), "vt.h"), D * P((0.3, 0.5), "vt.d")), bone, "vert", rnd=P((0.4, 0.7), "vt.r")))
            nr = int(g["n_rib"])
            for i in range(nr):
                f = i / max(nr - 1, 1)
                y = H * (P((0.74, 0.8), "rb.top") - P((0.38, 0.46), "rb.span") * f)
                rx = W * (P((0.3, 0.34), "rb.rx") * np.sin(np.pi * (P((0.264, 0.336), "k152c68") + P((0.484, 0.616), "k152c74") * f)) + P((0.04, 0.08), "rb.r0"))
                for sgn in (-1.0, 1.0):
                    pts = np.array([(sgn * W * P((0.0352, 0.0448), "k154c47"), y, z), (sgn * rx * P((0.45, 0.6), "rb.a"), y + H * P((0.03, 0.05), "rb.b"), z), (sgn * rx, y - H * P((0.02, 0.05), "rb.c") - H * P((0.0352, 0.0448), "k154c182") * f, z),
                                    (sgn * rx * P((0.8, 0.9), "rb.d"), y - H * P((0.09, 0.14), "rb.e") - H * P((0.0352, 0.0448), "k155c109") * f, z)])
                    bones.append(shapes.chain(pts, W * P((0.014, 0.02), "rb.t0"), W * P((0.012, 0.018), "rb.t1"), bone, "rib", seg=SEG_S))
            bones.append(shapes.box((0, H * P((0.5, 0.6), "st.y"), z), (W * P((0.05, 0.08), "st.w"), H * P((0.22, 0.3), "st.h"), D * P((0.3, 0.5), "st.d")), bone, "sternum", rnd=P((0.4, 0.7), "st.r")))
        else:
            hand_c = np.array([0.0, H * P((0.32, 0.4), "hd.y"), z])
            bones.append(shapes.box(hand_c, (W * P((0.34, 0.42), "hd.w"), H * P((0.2, 0.26), "hd.h"), D * P((0.3, 0.5), "hd.d")), bone, "palm", rnd=P((0.5, 0.8), "hd.r")))
            n_f = P((5, 5), "fg.n", integer=True)                      # a hand has five fingers (identity)
            for k in range(n_f):
                a = np.radians((k - 2) * P((11.0, 16.0), "fg.fan") + (-P((26.4, 33.6), "k162c71") if k == 0 else 0.0))
                base = hand_c + np.array([(k - 2) * W * P((0.075, 0.09), "fg.x"), H * P((0.09, 0.12), "fg.b"), 0.0])
                length = H * P((0.13, 0.17), "fg.l") * (1.0 if k not in (0, n_f - 1) else P((0.7, 0.85), "fg.short")) * (P((1.1, 1.25), "fg.mid") if k == 2 else 1.0)
                p0 = base
                for j in range(3):
                    p1 = p0 + np.array([np.sin(a) * length * P((0.9, 1.1), "fg.sx"), np.cos(a) * length, 0.0])
                    bones.append(shapes.capsule_at((p0 + p1) / 2, W * P((0.026, 0.034), "fg.r"), np.linalg.norm(p1 - p0) * P((0.5, 0.65), "fg.cl"), bone, "finger", rot=(0, 0, -np.degrees(a))))
                    bones.append(shapes.blob(p1, W * P((0.03, 0.04), "fg.j"), bone, "knuckle"))
                    p0 = p1
                    length *= P((0.8, 0.92), "fg.taper")
        out.append(Part(merge(bones), bmat, "bone"))
        out.append(Part(shapes.box((0, -H * P((0.02, 0.04), "stand.y"), 0), (W * P((0.5, 0.7), "stand.w"), H * P((0.05, 0.08), "stand.h"), D * P((2.0, 3.0), "stand.d")), frame_c, "stand", rnd=P((0.3, 0.5), "stand.r")), fmat, "stand"))
        er = W * P((0.06, 0.09), "eye.k") * g["eye_scale"]
        return self._done(out, np.array([0.0, H * P((0.9, 0.95), "eye.y"), z + er * P((0.2, 0.5), "eye.out")]), er, g, word, "xray")

    # ── nose ─────────────────────────────────────────────────────────────────
    def _nose(self, g, word):
        skin = kit.tint(hsv(g["hue1"], g["sat1"], g["val1"]), "skin")
        shade = tuple(P((0.82, 0.92), "sh.k") * x for x in skin)
        H, W = g["h"], g["w"]
        out = [Part(shapes.ell((0, H * P((0.45, 0.55), "face.y"), -W * P((0.12, 0.2), "face.z")), (W * P((0.62, 0.75), "face.w"), H * P((0.5, 0.58), "face.h"), W * P((0.12, 0.2), "face.d")), shade, "face", e=(P((0.6, 0.9), "face.e"), 1.0)), kit.matte("face.mat"), "body")]
        tip_r = W * P((0.2, 0.26), "tip.r") * (P((0.616, 0.784), "k183c47") + 0.5 * g["tip"])
        tip_c = np.array([0.0, H * P((0.2, 0.3), "tip.y"), W * P((0.12, 0.2), "tip.z")])
        out.append(Part(shapes.ell(tip_c, (tip_r * P((1.05, 1.25), "tip.w"), tip_r * P((0.9, 1.1), "tip.h"), tip_r), skin, "tip"), kit.glossy("tip.mat"), "tip"))
        top = np.array([0.0, H * P((0.85, 0.92), "br.top"), W * P((0.0, 0.06), "br.z")])
        out.append(Part(shapes.limb(top, tip_c + [0, tip_r * P((0.264, 0.336), "k187c61"), 0], W * P((0.1, 0.14), "br.r0"), tip_r * P((0.75, 0.9), "br.r1"), skin, "bridge", bow=P((0.0, 0.08), "br.bow")), kit.matte("br.mat"), "bridge"))
        for sgn in (-1.0, 1.0):
            out.append(Part(shapes.blob(tip_c + [sgn * tip_r * P((0.85, 1.1), "wg.x"), tip_r * P((0.05, 0.25), "wg.y"), -tip_r * P((0.05, 0.25), "wg.z")], tip_r * P((0.45, 0.6), "wg.r") * (P((0.528, 0.672), "k189c189") + P((0.528, 0.672), "k189c195") * g["wing"]), skin, "wing"), kit.glossy("wg.mat"), "wing"))
            out.append(Part(shapes.ell(tip_c + [sgn * tip_r * P((0.35, 0.5), "ns.x"), -tip_r * P((0.15, 0.35), "ns.y"), tip_r * P((0.78, 0.9), "ns.z")], (tip_r * P((0.17, 0.25), "ns.w"), tip_r * P((0.25, 0.35), "ns.h"), tip_r * P((0.12, 0.2), "ns.d")),
                                       (P((0.12, 0.25), "ns.r"), P((0.05, 0.12), "ns.g"), P((0.06, 0.14), "ns.b")), "nostril", rot=(P((-20.0, -5.0), "ns.pitch"), 0, sgn * P((5.0, 18.0), "ns.roll"))), kit.matte("ns.mat"), "nostril"))
        if g["freckles"] > P((0.4, 0.6), "fk.gate"):
            for i in range(P((4, 8), "fk.n", integer=True)):
                out.append(Part(shapes.blob((P((-1.0, 1.0), "fk.x") * tip_r * P((1.144, 1.456), "k194c78"), tip_c[1] + tip_r * P((0.5, 1.2), "fk.y"), tip_r * P((0.4, 0.75), "fk.z")), tip_r * P((0.04, 0.07), "fk.r"), tuple(P((0.55, 0.75), "fk.c") * x for x in skin), f"freckle{i}"), kit.matte("fk.mat"), "freckle"))
        er = W * P((0.09, 0.13), "eye.k") * g["eye_scale"]
        return self._done(out, np.array([0.0, H * P((0.68, 0.76), "eye.y"), W * P((0.0, 0.05), "eye.z") + er * P((0.5, 0.9), "eye.out")]), er, g, word, "nose")


register(ObjectBox())
__all__ = ["ObjectBox", "KINDS"]
