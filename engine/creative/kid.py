"""Procedural 3D toy kids (spec 15.1, rebuilt for v3): a kid is a *genome* (proportions, skin, hair generator, clothes, accessory)
built from the geometry kernel at render time - no sprite, no stored mesh. Every part is a joint-local mesh; ``Kid.parts_at`` runs
forward kinematics for a pose dict and keeps the lowest foot on the floor (so crouching lowers the pelvis, hopping lifts it).

Pose channels (natural directions): hop / sway (units) and, in degrees, yaw, lean, twist, tilt, nod, turn, and per side
sh_x (raise forward), sh_z (raise sideways), el (bend), hip_x (leg forward), hip_z (leg sideways), kn (knee bend).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.core.consts import (
    HMAT,
    KID_EYE_GAP,
    KID_EYE_OUT,
    KID_EYE_R,
    KID_EYE_UP,
    KID_MOUTH_D,
    KID_MOUTH_DROP,
    KID_MOUTH_H,
    KID_MOUTH_OUT,
    KID_MOUTH_W,
    QUAD,
    RING_M,
    RING_S,
    SEG_M,
    SEG_S,
    TAU,
)
from engine.core.params import P
from engine.creative import kit, parts
from engine.creative.eyes import draw_eye_style
from engine.geom import ops
from engine.geom import primitives as prim
from engine.geom.grammar import hsv
from engine.geom.material import Material
from engine.geom.mesh import Mesh, merge
from engine.geom.xform import compose, rot, scale, translate
from engine.render.eyes3d import eye_parts
from engine.render.letters3d import Part
from engine.render.toy import GPUMesh, ToyRenderer
from engine.unique.genome import Spec

HAIR = ["short", "bob", "pony", "bun", "spiky", "curly", "afro", "cap", "bald", "pigtails"]
TOPS = ["tee", "dress", "hoodie"]
ACCESSORIES = ["none", "glasses", "bow", "hat", "backpack", "headband", "none"]

KID_SPEC = Spec([
    P.hue([(0.02, 0.06, 2), (0.06, 0.1, 3), (0.0, 0.02, 1)], "skin_h", w=0.8), P((0.2, 0.62), "skin_s", w=0.5), P((0.3, 0.95), "skin_v", w=0.8),
    P((0.17, 0.25), "head_r"), P((0.9, 1.15), "head_w", w=0.5), P((0.19, 0.3), "torso_h"), P((0.13, 0.2), "torso_w"), P((0.1, 0.16), "torso_d", w=0.5),
    P((0.17, 0.27), "arm_len"), P((0.2, 0.31), "leg_len"), P((0.035, 0.062), "limb_r", w=0.6), P((0.04, 0.065), "hand_r", w=0.4),
    P((0.1, 0.17), "foot_len", w=0.5),
    P(HAIR, "hair", w=1.5), P.hue([(0.0, 1.0)], "hair_h", w=1.0), P((0.25, 1.0), "hair_s", w=0.5), P((0.12, 0.95), "hair_v", w=0.7),
    P(TOPS, "top", w=1.0), P.hue([(0.0, 1.0)], "top_h", w=1.5), P((0.5, 1.0), "top_s", w=0.5), P((0.7, 1.0), "top_v", w=0.5),
    P.hue([(0.0, 1.0)], "bot_h", w=1.2), P((0.4, 0.95), "bot_s", w=0.4), P((0.5, 0.95), "bot_v", w=0.4), P.hue([(0.0, 1.0)], "shoe_h", w=0.8),
    P(ACCESSORIES, "acc", w=1.0), P.hue([(0.0, 1.0)], "acc_h", w=0.8),
    P((0.85, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((0.7, 1.3), "mouth_w", w=0.4),
    P((0.0, 1.0), "style_seed", w=0.01),
])

LEFT, RIGHT = 1.0, -1.0


@dataclass
class KidPart:
    name: str
    gpu: GPUMesh
    mat: Material
    joint: str
    off: np.ndarray


# joint -> parent (None = root). Offsets are set per kid from its proportions.
PARENT = {"pelvis": None, "torso": "pelvis", "head": "torso", "sh_l": "torso", "sh_r": "torso", "el_l": "sh_l", "el_r": "sh_r",
          "hip_l": "pelvis", "hip_r": "pelvis", "kn_l": "hip_l", "kn_r": "hip_r"}
ORDER = ["pelvis", "torso", "head", "sh_l", "sh_r", "el_l", "el_r", "hip_l", "hip_r", "kn_l", "kn_r"]


def _col(mesh: Mesh, rgb) -> Mesh:
    return mesh.colored(tuple(float(c) for c in rgb))


def _limb(radius: float, length: float, rgb, key: str) -> Mesh:
    m = prim.capsule(radius, max(length - 2 * radius, radius), SEG_M, RING_S)
    return _col(kit.put(m, (0.0, -length / 2, 0.0), (0, 0, 0), (1, 1, 1), key), rgb)


def _hair_parts(g: dict, r: float, hc: np.ndarray, rgb, key: str) -> list[Mesh]:
    """Hair as a generator (cap + extras), all in the head joint's frame; ``hc`` is the head centre."""
    ell = lambda sx, sy, sz, at, k: _col(kit.put(parts.sphere(RING_M, SEG_M), hc + np.array(at) * r, (0, 0, 0), (sx * r, sy * r, sz * r), f"{key}.{k}"), rgb)  # noqa: E731
    style = g["hair"]
    out: list[Mesh] = []
    if style == "bald":
        return out
    if style == "afro":
        return [ell(P((1.25, 1.45), "afro.w"), P((1.15, 1.35), "afro.h"), P((1.1, 1.3), "afro.d"), (0, P((0.2, 0.35), "afro.y"), P((-0.3, -0.2), "afro.z")), "afro")]
    cap_back, cap_up = P((-0.3, -0.2), "cap.z"), P((0.18, 0.3), "cap.y")
    wide = P((1.0, 1.1), "cap.w") * (P((1.08, 1.18), "bob.w") if style in ("bob", "pigtails") else 1.0)
    out.append(ell(wide, P((0.98, 1.08), "cap.h"), P((1.0, 1.1), "cap.d"), (0, cap_up, cap_back), "cap"))
    if style == "bob":
        out.append(ell(wide * P((0.95, 1.0), "bob.w2"), P((0.7, 0.9), "bob.h"), P((0.95, 1.05), "bob.d"), (0, P((-0.15, 0.0), "bob.y"), P((-0.28, -0.2), "bob.z")), "bobx"))
    elif style == "pony":
        for i in range(2):
            out.append(ell(P((0.2, 0.28), f"pony.w{i}"), P((0.3, 0.5), f"pony.h{i}"), P((0.2, 0.28), f"pony.d{i}"),
                           (0, P((0.5, 0.75), f"pony.y{i}") - i * P((0.3, 0.45), "pony.drop"), P((-1.15, -0.95), f"pony.z{i}") - i * P((0.05, 0.15), "pony.out")), f"pony{i}"))
    elif style == "bun":
        out.append(ell(P((0.3, 0.42), "bun.w"), P((0.3, 0.42), "bun.h"), P((0.3, 0.42), "bun.d"), (0, P((1.0, 1.2), "bun.y"), P((-0.4, -0.25), "bun.z")), "bun"))
    elif style == "pigtails":
        for sgn in (-1.0, 1.0):
            out.append(ell(P((0.18, 0.26), "pig.w"), P((0.4, 0.6), "pig.h"), P((0.18, 0.26), "pig.d"), (sgn * P((1.0, 1.2), "pig.x"), P((-0.1, 0.3), "pig.y"), P((-0.3, -0.1), "pig.z")), "pig"))
    elif style == "spiky":
        n = P((5, 9), "spike.n", integer=True)
        for i in range(n):
            a = TAU * i / n + P((-0.2, 0.2), "spike.j")
            c = _col(kit.put(parts.cone(r * P((0.14, 0.2), "spike.r"), r * P((0.35, 0.55), "spike.h"), "spike"),
                             hc + np.array([np.cos(a) * P((0.65, 0.75), "spike.rx"), P((0.7, 1.0), "spike.y"), np.sin(a) * P((0.5, 0.6), "spike.rz") - P((0.2, 0.3), "spike.back")]) * r, (P((-25.0, 25.0), "spike.tx"), 0, P((-25.0, 25.0), "spike.tz")), (1, 1, 1), "spike"), rgb)
            out.append(c)
    elif style == "curly":
        n = P((9, 15), "curl.n", integer=True)
        for i in range(n):
            a = TAU * i / n
            out.append(ell(P((0.22, 0.32), "curl.s"), P((0.22, 0.32), "curl.s2"), P((0.22, 0.32), "curl.s3"),
                           (np.cos(a) * P((0.85, 1.0), "curl.rx"), P((0.55, 0.95), "curl.y"), np.sin(a) * P((0.6, 0.8), "curl.rz") - P((0.2, 0.4), "curl.back")), "curl"))
    elif style == "cap":
        out.append(_col(kit.put(parts.sphere(RING_S, SEG_M), hc + np.array([0, P((0.28, 0.4), "visor.y"), P((0.85, 1.0), "visor.z")]) * r, (P((10.0, 25.0), "visor.t"), 0, 0),
                               (P((0.75, 0.95), "visor.w") * r, P((0.06, 0.1), "visor.h") * r, P((0.5, 0.7), "visor.l") * r), "visor"), rgb * np.array(P((0.7, 0.9), "visor.dk"))))
    return out


def _accessory(g: dict, r: float, hc: np.ndarray, rgb, key: str) -> list[tuple[str, Mesh, str]]:
    """(name, mesh, joint) accessories; head ones are in the head frame, the backpack on the torso."""
    acc = g["acc"]
    out: list[tuple[str, Mesh, str]] = []
    if acc == "glasses":
        gr = r * P((0.34, 0.42), "gl.r")
        circ = np.array([[np.cos(a) * gr, np.sin(a) * gr, 0.0] for a in np.linspace(0, TAU, SEG_M + 1)])
        for sgn in (-1.0, 1.0):
            ring = prim.tube(circ, r * P((0.025, 0.04), "gl.t"), SEG_S)
            out.append(("glasses", _col(kit.put(ring, hc + np.array([sgn * r * P((0.32, 0.36), "gl.x"), r * P((0.1, 0.14), "gl.y"), r * P((0.92, 0.97), "gl.z")]), (0, 0, 0), (1, 1, 1), "gl"), rgb), "head"))
    elif acc == "bow":
        for sgn in (-1.0, 1.0):
            out.append(("bow", _col(kit.put(parts.sphere(RING_S, SEG_M), hc + np.array([sgn * P((0.2, 0.3), "bow.x"), P((0.95, 1.1), "bow.y"), P((0.2, 0.5), "bow.z")]) * r, (0, 0, sgn * P((10.0, 30.0), "bow.t")),
                                         (r * P((0.2, 0.28), "bow.sx"), r * P((0.12, 0.18), "bow.sy"), r * P((0.1, 0.14), "bow.sz")), "bow"), rgb), "head"))
        out.append(("bow", _col(kit.put(parts.sphere(RING_S, SEG_M), hc + np.array([0, P((0.95, 1.1), "bowc.y"), P((0.2, 0.5), "bowc.z")]) * r, (0, 0, 0), (r * P((0.08, 0.12), "bowc.s"),) * 3, "bowc"), rgb * P((0.6, 0.8), "bowc.dk")), "head"))
    elif acc == "hat":
        prof = np.array([[0.0, 0.0], [P((0.95, 1.1), "hat.br"), 0.0], [P((0.95, 1.1), "hat.br2"), P((0.08, 0.12), "hat.bt")], [P((0.6, 0.75), "hat.cr"), P((0.12, 0.18), "hat.cb")],
                         [P((0.5, 0.65), "hat.ct"), P((0.6, 0.9), "hat.h")], [0.0, P((0.6, 0.9), "hat.h2") + P((0.01, 0.03), "hat.tip")]])
        out.append(("hat", _col(kit.put(prim.lathe(prof, SEG_M), hc + np.array([0, P((0.8, 0.95), "hat.y"), -P((0.0, 0.1), "hat.z")]) * r, (P((-8.0, 8.0), "hat.tx"), 0, P((-8.0, 8.0), "hat.tz")), (r, r, r), "hat"), rgb), "head"))
    elif acc == "headband":
        ang = np.linspace(-P((0.8, 1.0), "hb.arc"), P((0.8, 1.0), "hb.arc2"), SEG_M)
        path = np.array([[np.sin(a) * r * P((1.0, 1.06), "hb.w"), r * P((0.55, 0.7), "hb.y") + np.cos(a) * r * P((0.25, 0.4), "hb.h"), np.cos(a) * r * P((0.1, 0.2), "hb.z")] for a in ang])
        out.append(("headband", _col(kit.put(prim.tube(path, r * P((0.05, 0.08), "hb.t"), SEG_S), hc + np.array([0, r * P((0.45, 0.55), "hb.oy"), r * P((0.25, 0.35), "hb.oz")]), (0, 0, 0), (1, 1, 1), "hb"), rgb), "head"))
    elif acc == "backpack":
        out.append(("backpack", _col(kit.put(prim.rounded_box(1, 1, 1, P((0.3, 0.5), "bp.rnd")), np.array([0.0, g["torso_h"] * P((0.45, 0.6), "bp.y"), -g["torso_d"] * P((0.9, 1.1), "bp.z")]), (0, 0, 0),
                                              (g["torso_w"] * P((0.8, 1.0), "bp.w"), g["torso_h"] * P((0.6, 0.8), "bp.h"), g["torso_d"] * P((0.5, 0.8), "bp.d")), "bp"), rgb), "torso"))
    return out


class Kid:
    """One kid: GPU parts per joint + FK. Build inside ``build_context`` (micro draws) with ``Kid.build``."""

    def __init__(self, tr: ToyRenderer, g: dict):
        self.tr, self.g = tr, g
        self.parts: list[KidPart] = []
        self.eye_style = draw_eye_style("eyes")
        self.mouth_mat = Material(tint=(P((0.35, 0.55), "mouth.r"), P((0.05, 0.15), "mouth.g"), P((0.07, 0.15), "mouth.b")), spec=P((0.3, 0.5), "mouth.spec"), shin=P((30.0, 50.0), "mouth.shin"), rim=0.0)
        self.joint_off: dict[str, np.ndarray] = {}
        self.foot_drop = 0.0
        self.height = 0.0
        self.head_c = np.zeros(3)
        self._pending: dict = {}
        self._build()
        self._finish()

    def _add(self, name: str, mesh: Mesh, joint: str, mat: Material) -> None:
        """Collect a joint-local mesh; ``_finish`` merges everything of one joint and material into a single GPU part (draw calls)."""
        self._pending.setdefault((joint, id(mat)), (mat, []))[1].append(mesh)

    def _finish(self) -> None:
        for (joint, _m), (mat, meshes) in self._pending.items():
            self.parts.append(KidPart(joint, self.tr.upload(merge(meshes)), mat, joint, np.eye(HMAT, dtype=np.float32)))
        self._pending = {}

    def _build(self) -> None:
        g = self.g
        skin = np.array(kit.tint(hsv(g["skin_h"], g["skin_s"], g["skin_v"]), "skin"))
        hair = np.array(kit.tint(hsv(g["hair_h"], g["hair_s"], g["hair_v"]), "hair"))
        top = np.array(kit.tint(hsv(g["top_h"], g["top_s"], g["top_v"]), "top"))
        bot = np.array(kit.tint(hsv(g["bot_h"], g["bot_s"], g["bot_v"]), "bot"))
        shoe = np.array(kit.tint(hsv(g["shoe_h"], P((0.5, 0.95), "shoe.s"), P((0.6, 1.0), "shoe.v")), "shoe"))
        acc = np.array(kit.tint(hsv(g["acc_h"], P((0.5, 1.0), "acc.s"), P((0.6, 1.0), "acc.v")), "acc"))
        r, th, tw, td, al, ll, lr = g["head_r"], g["torso_h"], g["torso_w"], g["torso_d"], g["arm_len"], g["leg_len"], g["limb_r"]
        matte, rub = kit.matte("kid.mat"), kit.rubber("kid.shoe")
        # joint offsets in the parent's frame
        self.joint_off = {"pelvis": np.zeros(3), "torso": np.zeros(3), "head": np.array([0.0, th, 0.0]),
                          "sh_l": np.array([tw / 2 + lr * P((0.4, 0.8), "sh.out"), th * P((0.86, 0.94), "sh.y"), 0.0]),
                          "sh_r": np.array([-(tw / 2 + lr * P((0.4, 0.8), "sh.out2")), th * P((0.86, 0.94), "sh.y2"), 0.0]),
                          "el_l": np.array([0.0, -al, 0.0]), "el_r": np.array([0.0, -al, 0.0]),
                          "hip_l": np.array([tw * P((0.22, 0.3), "hip.x"), 0.0, 0.0]), "hip_r": np.array([-tw * P((0.22, 0.3), "hip.x2"), 0.0, 0.0]),
                          "kn_l": np.array([0.0, -ll, 0.0]), "kn_r": np.array([0.0, -ll, 0.0])}
        body_e = P((0.6, 1.0), "torso.e")
        torso = prim.superellipsoid(1, 1, 1, body_e, body_e, RING_M, SEG_M)
        if g["top"] == "dress":
            torso = ops.taper(torso, 1, P((-0.2, -0.05), "dress.taper"))
        torso = kit.put(torso, (0.0, th / 2, 0.0), (0, 0, 0), (tw / 2, th / 2, td / 2), "torso")
        self._add("torso", _col(torso, top), "torso", matte)
        if g["top"] == "dress":
            dl = ll * P((0.5, 0.75), "skirt.len")
            prof = np.array([[0.0, -dl], [tw * P((0.85, 1.2), "skirt.w"), -dl], [tw * P((0.5, 0.62), "skirt.top"), th * P((0.0, 0.1), "skirt.y")], [0.0, th * P((0.04, 0.12), "skirt.y2")]])
            self._add("skirt", _col(prim.lathe(prof, SEG_M), top * P((0.9, 1.0), "skirt.dk")), "pelvis", matte)
        else:
            sh = prim.superellipsoid(1, 1, 1, P((0.6, 0.9), "shorts.e"), P((0.6, 0.9), "shorts.e2"), RING_S, SEG_M)
            self._add("shorts", _col(kit.put(sh, (0.0, -ll * P((0.0, 0.1), "shorts.y"), 0.0), (0, 0, 0), (tw * P((0.52, 0.62), "shorts.w"), ll * P((0.22, 0.32), "shorts.h"), td * P((0.6, 0.72), "shorts.d")), "shorts"), bot),
                      "pelvis", matte)
        # head + hair + face-adjacent parts
        self.head_c = np.array([0.0, r * P((0.88, 0.96), "head.y"), 0.0])
        head = kit.put(prim.superellipsoid(1, 1, 1, P((0.8, 1.0), "head.e"), P((0.8, 1.0), "head.e2"), RING_M, SEG_M), self.head_c, (0, 0, 0), (r * g["head_w"], r, r * P((0.92, 1.0), "head.d")), "head")
        self._add("head", _col(head, skin), "head", matte)
        for m in _hair_parts(g, r, self.head_c, hair, "hair"):
            self._add("hair", m, "head", matte)
        for nm, m, joint in _accessory(g, r, self.head_c, acc, "acc"):
            self._add(nm, m, joint, kit.glossy("kid.acc"))
        for sgn, side in ((LEFT, "l"), (RIGHT, "r")):
            sleeve = P.flag("sleeve") or g["top"] == "hoodie"
            self._add("arm", _limb(lr, al, top if sleeve else skin, "arm"), f"sh_{side}", matte)
            self._add("forearm", _limb(lr * P((0.85, 0.95), "fa.r"), al, skin, "forearm"), f"el_{side}", matte)
            self._add("hand", _col(kit.put(parts.sphere(RING_S, SEG_M), (0.0, -al, 0.0), (0, 0, 0), (g["hand_r"],) * 3, "hand"), skin), f"el_{side}", matte)
            shorts = g["top"] != "dress" and P.flag("bare.legs")
            self._add("thigh", _limb(lr * P((1.0, 1.15), "th.r"), ll, bot if shorts else skin, "thigh"), f"hip_{side}", matte)
            self._add("shin", _limb(lr * P((0.85, 0.95), "sh.r"), ll, skin, "shin"), f"kn_{side}", matte)
            fh = lr * P((1.3, 1.6), "foot.h")
            self.foot_drop = ll + fh * P((0.55, 0.65), "foot.drop") if side == "l" else self.foot_drop
            shoe_m = prim.superellipsoid(1, 1, 1, P((0.6, 0.9), "shoe.e"), P((0.6, 0.9), "shoe.e2"), RING_S, SEG_M)
            self._add("shoe", _col(kit.put(shoe_m, (0.0, -ll - fh * P((0.1, 0.2), "shoe.y"), g["foot_len"] * P((0.2, 0.3), "shoe.z")), (0, 0, 0),
                                           (lr * P((1.3, 1.6), "shoe.w"), fh / 2, g["foot_len"] / 2), "shoe"), shoe), f"kn_{side}", rub)
        self.height = ll * 2 + th + r * 2 + P((0.0, 0.03), "height.pad")

    # ── skeleton ────────────────────────────────────────────────────────────
    def fk(self, p: dict) -> tuple[dict[str, np.ndarray], float]:
        """Joint matrices (kid-root space, pelvis at the origin) and the root height that puts the lowest foot on the floor."""
        g = self.g
        m: dict[str, np.ndarray] = {}
        rot_of = {
            "pelvis": rot("y", p.get("yaw", 0.0)),
            "torso": compose(rot("x", -p.get("lean", 0.0)), rot("y", p.get("twist", 0.0)), rot("z", p.get("tilt", 0.0))),
            "head": compose(rot("x", -p.get("nod", 0.0)), rot("y", p.get("turn", 0.0)), rot("z", p.get("htilt", 0.0))),
        }
        for s, side in ((LEFT, "l"), (RIGHT, "r")):
            rot_of[f"sh_{side}"] = compose(rot("z", s * p.get(f"sh_z_{side}", 0.0)), rot("x", -p.get(f"sh_x_{side}", 0.0)))
            rot_of[f"el_{side}"] = rot("x", -p.get(f"el_{side}", 0.0))
            rot_of[f"hip_{side}"] = compose(rot("z", s * p.get(f"hip_z_{side}", 0.0)), rot("x", -p.get(f"hip_x_{side}", 0.0)))
            rot_of[f"kn_{side}"] = rot("x", p.get(f"kn_{side}", 0.0))
        for j in ORDER:
            local = compose(translate(*self.joint_off[j]), rot_of[j])
            m[j] = local if PARENT[j] is None else m[PARENT[j]] @ local
        lowest = min(float((m[f"kn_{side}"] @ np.array([0.0, -(self.foot_drop - g["leg_len"]), 0.0, 1.0]))[1]) for side in ("l", "r"))
        return m, -lowest + p.get("hop", 0.0)

    def head_mat(self, joints: dict[str, np.ndarray]) -> np.ndarray:
        return joints["head"]

    def parts_at(self, p: dict, f: int, rig, mouth: int, joints: dict | None = None) -> list[Part]:
        joints = joints or self.fk(p)[0]
        out = [Part(kp.gpu, kp.mat, (joints[kp.joint] @ kp.off).astype(np.float32)) for kp in self.parts]
        g, r = self.g, self.g["head_r"]
        pupil, lid = rig.state(f)
        er = r * KID_EYE_R * g["eye_scale"] * self.eye_style.size_mul
        ey = self.head_c[1] + r * KID_EYE_UP
        ez = self.head_c[2] + r * KID_EYE_OUT
        hm = joints["head"]
        for ep in eye_parts(self.tr, (0.0, ey, ez), er, er * KID_EYE_GAP * g["eye_gap"] * self.eye_style.gap_mul, self.eye_style, pupil, lid):
            ep.local = (hm @ ep.local).astype(np.float32)
            out.append(ep)
        mw = r * KID_MOUTH_W[mouth] * g["mouth_w"]
        mh = r * KID_MOUTH_H[mouth]
        out.append(Part(self.tr.unit_sphere(), self.mouth_mat, (hm @ compose(translate(0.0, self.head_c[1] - r * KID_MOUTH_DROP, self.head_c[2] + r * KID_MOUTH_OUT), scale(mw, mh, r * KID_MOUTH_D))).astype(np.float32)))
        return out

    def release(self) -> None:
        for kp in self.parts:
            kp.gpu.release()


__all__ = ["KID_SPEC", "Kid", "QUAD"]
