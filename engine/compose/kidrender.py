"""Drawing for toy kids and 'dancing letters' (derived spec §15.1-15.2).

``KidActor.draw`` poses the recoloured part sprites through ``Skeleton.fk`` and composites them in
the right z-order; faces use the existing googly EyeRig (so the kids share the letters' look and
physics). ``LetterLimbs`` gives a letter sprite little gloved arms and boots from the same parts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from engine.assets.kids import KidParts, Palette
from engine.compose import imaging as I  # noqa: N812
from engine.compose.cast import KidSpec
from engine.compose.dance import Pose, Skeleton
from engine.compose.easing import smoothstep
from engine.compose.eyes import EyeRig, EyeState
from engine.compose.sprites import EyeBank

_PARTS: dict[tuple[str, int], KidParts] = {}
BASE_BU = 240.0            # fixed px-per-BU of the shared part banks (depth scale is applied in the transform)


def parts_for(prop: str, px_per_bu: float = BASE_BU) -> KidParts:
    """One recoloured-part bank per (proportion, size bucket). Callers pass a *fixed* size and scale in the
    affine, so sliding between depths never re-samples or re-colours a sprite."""
    key = (prop, int(round(px_per_bu / 10.0)))
    if key not in _PARTS:
        _PARTS[key] = KidParts(prop, key[1] * 10.0)
    return _PARTS[key]


def _foot_shadow(w: int) -> np.ndarray:
    h = max(int(w * 0.32), 4)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((xx - (w - 1) / 2) / (w / 2), (yy - (h - 1) / 2) / (h / 2))
    a = np.clip(1.0 - r, 0, 1) ** 0.9 * 0.5
    out = np.zeros((h, w, 4), np.uint8)
    out[..., 3] = (a * 255).astype(np.uint8)
    return out


@dataclass
class KidActor:
    spec: KidSpec
    assets_eyes: EyeBank
    rng: np.random.Generator
    n_frames: int
    fps: int = 30

    def __post_init__(self) -> None:
        s = self.spec
        self.palette = Palette(skin=s.skin, hair=s.hair_color if hasattr(s, "hair_color") else s.hair,
                               top=s.top, bottom=s.bottom, shoes=s.shoes, acc=s.acc_color)
        self._rig: EyeRig | None = None
        self._shadow: dict[int, np.ndarray] = {}

    def rig(self) -> EyeRig:
        """ONE rig per kid at the fixed base size: its blink/wink/saccade schedule is drawn once from the
        kid's own RNG, so it can never depend on render order or on the kid's depth."""
        if self._rig is None:
            kp = parts_for(self.spec.proportion)
            eye_d = 0.50 * kp.params["head"] * kp.s * kp.k
            self._rig = EyeRig(self.assets_eyes, eye_d, self.rng, self.fps, self.n_frames, face_pop_start=-1000)
        return self._rig

    # ── geometry ────────────────────────────────────────────────────────────
    def skeleton(self, px_per_bu: float) -> tuple[Skeleton, KidParts]:
        kp = parts_for(self.spec.proportion)
        return Skeleton(kp.params, px_per_bu), kp

    def draw(self, canvas: np.ndarray, pose: Pose, x: float, floor_y: float, px_per_bu: float,
             eye: EyeState | None = None, opacity: float = 1.0, foot_shadow: bool = True) -> dict:
        sk, kp = self.skeleton(px_per_bu)
        z = px_per_bu / (kp.s * kp.k)                       # sprite zoom for this depth
        pal = self.palette
        root = (x, sk.standing_pelvis_y(floor_y))
        j = sk.fk(pose, root)
        cx = j["turn_cx"]
        sy = 1.0 - 0.13 * pose.squash
        sx_body = (1.0 + 0.09 * pose.squash) * cx
        # squash anchored at the pelvis: pull the whole figure down so the feet stay planted
        # (done by scaling around the floor: translate joints' y toward floor)
        # ── shadows (foot-plant contact) ────────────────────────────────────
        if foot_shadow:
            for side in (0, 1):
                fx, fy = j["foot"][side]
                h = max(0.0, floor_y - fy)
                a = (1.0 - smoothstep(h / (0.35 * sk.height_px * 0.25))) * 0.9
                w = int(max(px_per_bu * 0.55, 8))
                sh = self._shadow.setdefault(w, _foot_shadow(w))
                M = I.affine((sh.shape[1] / 2, sh.shape[0] / 2), (fx, floor_y + 1.5), 1.0, 1.0)
                I.draw(canvas, sh, M, opacity=a * opacity)

        def part(name, pos, rot, sx=1.0, sy_=1.0, key="pivot", flip=False):
            if not kp.has(name):
                return None
            img = kp.get(name, pal, flip)
            piv = kp.point(name, key)
            if flip:
                piv = (img.shape[1] - piv[0], piv[1])
            M = I.affine(piv, pos, sx * z, sy_ * z, rot)
            I.draw(canvas, img, M, opacity=opacity)
            return M

        s = self.spec
        pel = j["pelvis"]
        # back layer
        acc = s.accessory
        head_rot = j["ang"]["head"]
        part(f"hair_back_{s.hair_style}", j["neck"], head_rot, sx_body, sy)
        if acc == "backpack":
            part("acc_backpack", pel, j["ang"]["torso"], sx_body, sy)
        # legs then torso then arms (arms in front so claps/points read)
        for side in (1, 0):
            part("thigh", j["hip"][side], -j["ang"]["leg1"][side], sx_body, 1.0)
            part("shin_shoe", j["knee"][side], -j["ang"]["leg2"][side], sx_body, 1.0)
        part("torso", pel, j["ang"]["torso"], sx_body, sy)
        for side in (1, 0):
            part("upper_arm", j["shoulder"][side], -j["ang"]["arm1"][side], 1.0, 1.0)
            part("forearm", j["elbow"][side], -j["ang"]["arm2"][side], 1.0, 1.0)
        Mh = part("head", j["neck"], head_rot, sx_body, sy)
        part(f"hair_front_{s.hair_style}", j["neck"], head_rot, sx_body, sy)
        # face (googly eyes + mouth) on top of hair so a fringe never hides the eyes
        if eye is not None and Mh is not None and abs(cx) > 0.35:
            fc = kp.point("head", "face_center")
            self.rig().draw(canvas, eye, Mh, fc)
        if acc in ("glasses", "cap", "bow"):
            part(f"acc_{acc}", j["neck"], head_rot, sx_body, sy)
        return j


def kid_height_bu(kp_params: dict) -> float:
    return kp_params["leg"][0] + kp_params["leg"][1] + kp_params["leg"][2] + kp_params["th"] + 2 * kp_params["head"]


# ───────────────────────── dancing letters ─────────────────────────
def letter_attach(sprite: np.ndarray, origin: tuple[float, float], cap_px: float) -> dict:
    """Shoulder/hip attach points (in sprite px) found from the glyph silhouette: shoulders at the left/
    right edge of the body at ~58 % cap height, hips at 28 %/72 % of the footprint width."""
    a = sprite[..., 3] > 40
    oy = int(origin[1])
    bot = min(int(oy), a.shape[0] - 1)

    def edge_at(y):
        row = a[int(np.clip(y, 0, a.shape[0] - 1))]
        xs = np.where(row)[0]
        return (float(xs.min()), float(xs.max())) if len(xs) else (origin[0] - cap_px * 0.3, origin[0] + cap_px * 0.3)

    ysh = bot - 0.58 * cap_px
    lo, hi = edge_at(ysh)
    fy = bot - 0.04 * cap_px
    f0, f1 = edge_at(fy)
    return {"shoulder": [(hi, ysh), (lo, ysh)],           # side 0 = screen-right
            "hip": [(f0 + 0.70 * (f1 - f0), bot), (f0 + 0.30 * (f1 - f0), bot)]}


class LetterLimbs:
    """Little gloved arms + boots for a letter sprite, from the same part family (chibi)."""

    def __init__(self, cap_px: float, boot_color: str = "#7a4a2a", glove_color: str = "#ffffff"):
        self.cap = cap_px
        self.kp = parts_for("chibi", 0.64 * cap_px)
        self.pal = Palette(skin="#ffffff", hair="#ffffff", top=glove_color, bottom=glove_color,
                           shoes=boot_color, acc=glove_color)

    def draw_back(self, canvas, M_body, attach, pose: Pose) -> None:
        """Legs (drawn behind the letter)."""
        for side in (1, 0):
            hx, hy = attach["hip"][side]
            ang = pose.hip[side]
            self._limb(canvas, M_body, (hx, hy), "leg_boot", -ang)

    def draw_front(self, canvas, M_body, attach, pose: Pose) -> None:
        for side in (1, 0):
            sx, sy = attach["shoulder"][side]
            a1 = pose.shoulder[side] + (14 if side == 0 else -14)
            self._limb(canvas, M_body, (sx, sy), "upper_arm", -a1)
            # forearm hangs from the end of the upper arm
            ua = self.kp.params["arm"][0] * self.kp.s * self.kp.k
            dx, dy = math.sin(math.radians(a1)) * ua, math.cos(math.radians(a1)) * ua
            a2 = a1 + pose.elbow[side]
            self._limb(canvas, M_body, (sx + dx, sy + dy), "forearm_glove", -a2)

    def _limb(self, canvas, M_body, pt, name, rot) -> None:
        if not self.kp.has(name):
            return
        img = self.kp.get(name, self.pal)
        piv = self.kp.point(name, "pivot")
        # position the limb in letter-sprite space, then through the letter's body transform
        local = I.affine(piv, pt, 1.0, 1.0, rot)
        I.draw(canvas, img, I.compose(M_body, local))
