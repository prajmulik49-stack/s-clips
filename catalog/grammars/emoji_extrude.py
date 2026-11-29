"""emoji_extrude: the coverage fallback (spec v3 section 3). Any word whose Unicode emoji exists in the bundled Noto set becomes a chunky 3D toy:
the emoji's colour layers are extruded with a small z-stack relief and bevel, a dark sticker outline sits behind them, and the googly-eye rig goes on its "face".

Identity = the emoji's silhouette (``meta["ref_poly"]``; ``catalog/identity.yaml`` requires an IoU with it). Free per build: hue / chroma / lightness shifts (small, so an
apple stays red-ish), per-layer jitter, depth, relief step, bevel, outline width, squash / stretch, eye size and place. Nothing is stored: the SVG is parsed at build time."""
from __future__ import annotations

import numpy as np
from shapely.affinity import scale as shp_scale
from shapely.ops import unary_union

from engine.core.consts import QUAD, RING_L
from engine.core.oklch import shift
from engine.core.params import P
from engine.creative import kit
from engine.emoji import find_emoji, layers, polygons
from engine.geom.grammar import Built, Grammar, Part, normalise, register
from engine.geom.mesh import merge, transform
from engine.geom.text import extrude_polygon
from engine.geom.xform import translate
from engine.lexicon import load_lexicon, norm
from engine.unique.genome import Spec


def emoji_for(word: str) -> str | None:
    e = load_lexicon().by_word.get(norm(word))
    return (e.emoji if e and e.emoji else None) or find_emoji(word)


class EmojiExtrude(Grammar):
    name = "emoji_extrude"
    required_parts = ("layer", "outline")
    spec = Spec([
        P((0.1, 0.28), "depth"), P((0.004, 0.014), "relief", w=0.6), P((0.008, 0.03), "bevel", w=0.6), P((0.012, 0.045), "outline"),
        P((-0.05, 0.05), "hue", w=1.5), P((0.85, 1.2), "chroma"), P((-0.05, 0.08), "light", w=0.8), P((0.0, 1.0), "layer_jit", w=0.5),
        P((0.9, 1.12), "sx", w=0.6), P((0.0, 1.0), "puff", w=0.5), P((0.0, 1.0), "gloss", w=0.5),
        P((0.8, 1.3), "eye_scale", w=0.5), P((0.85, 1.25), "eye_gap", w=0.4), P((0.5, 0.75), "eye_y", w=0.5), P((-0.7, 0.7), "pupil_x", w=0.2), P((-0.6, 0.5), "pupil_y", w=0.2),
    ])

    def restrict(self, word: str) -> dict:
        return {}

    def verify(self, built: Built) -> list[str]:
        """Layers are many separate extrusions (each closed on its own, overlapping in z): the manifold test of the base class does not apply; the
        silhouette rule in catalog/identity.yaml is the identity check."""
        bad = [f"missing part {n}" for n in self.required_parts if n not in {p.name for p in built.parts}]
        return bad + ([] if np.isfinite(built.merged().pos).all() else ["non-finite vertices"])

    def _build(self, g: dict, word: str) -> Built:
        cp = emoji_for(word)
        if cp is None:
            raise ValueError(f"no emoji for {word!r}")
        lay = layers(cp)
        sx = g["sx"]
        out_w = g["outline"]
        shape_union = unary_union([layer.geom for layer in lay])
        meshes, z = [], 0.0
        d = g["depth"] * P((0.9, 1.1), "depth.k")
        for i, layer in enumerate(lay):
            col = shift(layer.rgb, g["hue"] + g["layer_jit"] * P((-0.02, 0.02), "lj.h"), (g["chroma"] - 1.0) * P((0.088, 0.112), "k55c111") + g["layer_jit"] * P((-0.02, 0.02), "lj.c"),
                        g["light"] + g["layer_jit"] * P((-0.03, 0.03), "lj.l"))
            step = g["relief"] * P((0.8, 1.2), "relief.k")
            depth = d * (P((0.396, 0.504), "k58c25") + P((0.484, 0.616), "k58c32") * g["puff"] * (1.0 if i == 0 else P((0.4, 1.0), "puff.k"))) if i else d
            for poly in polygons(shp_scale(layer.geom, sx, 1.0, origin=(0, 0))):
                try:
                    m = extrude_polygon(poly, depth, min(g["bevel"], depth / P((2.2, 2.8), "k61c77")), 3)
                except Exception:  # noqa: BLE001 - a degenerate sliver of a layer is dropped, not fatal
                    continue
                meshes.append(transform(m, translate(0.0, 0.0, z)).colored(tuple(float(c) for c in col)))
            z += step
        parts = [Part(merge(meshes), kit.glossy("emoji.mat") if g["gloss"] > P((0.45, 0.6), "gloss.gate") else kit.matte("emoji.mat"), "layer")]
        sticker = shp_scale(shape_union, sx, 1.0, origin=(0, 0)).buffer(out_w, RING_L // 2 + QUAD)
        olines = []
        for poly in polygons(sticker):
            try:
                olines.append(extrude_polygon(poly, d * P((0.7, 0.9), "out.d"), min(g["bevel"], d / 3), 3))
            except Exception:  # noqa: BLE001
                continue
        dark = (P((0.07, 0.2), "out.r"), P((0.07, 0.2), "out.g"), P((0.07, 0.2), "out.b"))
        parts.insert(0, Part(merge([transform(m, translate(0.0, 0.0, -d * P((0.176, 0.224), "k75c74"))).colored(dark) for m in olines]), kit.matte("out.mat"), "outline"))
        x0, y0, x1, y1 = sticker.bounds
        er = (y1 - y0) * P((0.07, 0.1), "eye.k") * g["eye_scale"]
        eye_pos = np.array([0.0, y0 + (y1 - y0) * g["eye_y"], d * 0.5 + z + er * P((0.1, 0.3), "eye.out")])
        parts, ep, er2, eg, s = normalise(parts, eye_pos, er, er * P((2.0, 2.5), "eye.gapk") * g["eye_gap"])
        built = Built(parts, ep, er2, eg, pupil=(g["pupil_x"], g["pupil_y"]), meta={"scale": s, "word": word, "emoji": cp})
        built.meta["ref_poly"] = sticker                                  # the silhouette this word must keep (normalised space, y up)
        return built


register(EmojiExtrude())
__all__ = ["EmojiExtrude", "emoji_for"]
