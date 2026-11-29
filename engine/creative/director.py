"""Creative director (spec v3 pipeline step 3): plans one letter block - and the video-level stage - from the seed tree.

Every entity draws from its own node (``video/block/K/object``, ``.../letter_upper``, ``video/stage`` ...), so adding a draw to one
entity never shifts another. Macro/meso choices are genomes selected by maximin against the registry history; micro values are
drawn when the entity is built. Everything sampled is written to the variation log.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

from engine.color import delta_e_hex
from engine.core.consts import BEAT_Q, BLOCK_BEATS, CAND_K, CAND_K_HERO, FPS, MIN_ACCENT_DE, SEC_PER_MIN, TRIES_LETTER
from engine.core.oklch import hex_of
from engine.core.params import P, build_context
from engine.core.seedtree import Node, SeedTree
from engine.core.variation import ParamLog
from engine.creative.camera import CAMERA_SPEC
from engine.creative.letters import letter_spec
from engine.creative.look import Look, draw_look
from engine.creative.motion import MOTION_SPEC, ActionStyle, EnterStyle, IdleStyle, draw_enter, styles_from_genome
from engine.creative.stage import STAGE_SPEC, palette
from engine.geom.grammar import GRAMMARS
from engine.geom.legibility import legible_fonts
from engine.geom.text import font_paths
from engine.unique import genome as G
from engine.unique.fingerprint import too_similar
from engine.unique.store import GenomeStore, choose

ACTIONS = ["hop", "sway", "spin", "wiggle", "walk_bob"]


@dataclass
class Layout:
    x_sep: float
    up_scale: float
    lo_ratio: float
    obj_scale: float
    obj_z: float
    obj_dx: float
    yaw_obj: float
    yaw_obj_swing: float
    drop_h: float
    light_orbit: float
    light_rate: float
    cap_y: float
    cap_w: float
    cap_roll: float
    cap_bob: float
    wipe_kind: int
    swap_sides: bool


@dataclass
class Timeline:
    """Quarter-beat positions of the hits (all land on the beat grid), block length in beats."""
    up_q: int
    lo_q: int
    obj_q: int
    cap_q: int
    wipe_q: int
    wipe_len_q: int
    beats: int
    frames: dict | None = None      # lyric-driven blocks: explicit frames {up, lo, obj, cap, wipe, wipe_len, n} on the real beat map


@dataclass
class MacroStyle:
    dark_top: float
    dark_mid: float
    dark_bot: float
    dark_floor: float
    reflect: float
    scale: float
    yaw_mid: float
    yaw_swing: float
    swing_period: float
    eye_x: float
    eye_dx: float
    eye_y: float
    eye_z: float
    dolly: float
    fov: float
    light_amp: float
    light_period: float
    key_gain: float
    glow_y: float
    target_y: float


@dataclass
class CaptionStyle:
    font: str
    px: int
    stroke: int
    colors: tuple[tuple[float, float, float], tuple[float, float, float]]
    sep: str


@dataclass
class BlockPlan:
    k: int
    letter: str
    word: str
    grammar: str
    bpm: float
    nodes: dict[str, str]
    stage_g: dict
    camera_g: dict
    upper_g: dict
    lower_g: dict
    obj_g: dict
    layout: Layout
    timeline: Timeline
    look: Look
    enter: dict[str, EnterStyle]
    idle: dict[str, IdleStyle]
    action: ActionStyle
    macro: MacroStyle
    caption: CaptionStyle
    motion_g: dict = field(default_factory=dict)
    obj_hash: int | None = None
    notes: list[str] = field(default_factory=list)
    build_word: str = ""            # the word the grammar builds (differs from ``word`` for phrases such as "ice cream truck")

    @property
    def beat_f(self) -> float:
        return FPS * SEC_PER_MIN / self.bpm

    @property
    def n_frames(self) -> int:
        if self.timeline.frames:
            return int(self.timeline.frames["n"])
        return int(round(self.timeline.beats * self.beat_f))


def draw_layout(key: str) -> Layout:
    return Layout(x_sep=P((1.3, 1.75), f"{key}.xsep"), up_scale=P((1.1, 1.38), f"{key}.upS"), lo_ratio=P((1.05, 1.3), f"{key}.loR"),
                  obj_scale=P((1.2, 1.6), f"{key}.objS"), obj_z=P((0.1, 0.5), f"{key}.objz"), obj_dx=P((-0.2, 0.2), f"{key}.objdx"),
                  yaw_obj=P((8.0, 26.0), f"{key}.yawo"), yaw_obj_swing=P((0.0, 10.0), f"{key}.yawsw"), drop_h=P((3.4, 6.0), f"{key}.drop"),
                  light_orbit=P((0.1, 0.5), f"{key}.lorb"), light_rate=P((0.5, 1.4), f"{key}.lrate"), cap_y=P((-0.9, -0.72), f"{key}.capy"),
                  cap_w=P((0.62, 0.92), f"{key}.capw"), cap_roll=P((-3.0, 3.0), f"{key}.capr"), cap_bob=P((0.0, 0.02), f"{key}.capb"),
                  wipe_kind=P([0, 1, 2], f"{key}.wipe"), swap_sides=P.flag(f"{key}.swap"))


def draw_timeline(key: str) -> Timeline:
    up = P((1, 4), f"{key}.up", integer=True)
    lo = up + P((3, 6), f"{key}.lo", integer=True)
    obj = lo + P((3, 6), f"{key}.obj", integer=True)
    cap = obj + P((1, 3), f"{key}.cap", integer=True)
    wipe = max(cap + P((6, 11), f"{key}.wipe", integer=True), P((16, 22), f"{key}.wipemin", integer=True))
    return Timeline(up, lo, obj, cap, wipe, P((1, 3), f"{key}.wipelen", integer=True), BLOCK_BEATS)


def draw_macro(key: str) -> MacroStyle:
    return MacroStyle(dark_top=P((0.12, 0.3), f"{key}.dtop"), dark_mid=P((0.3, 0.55), f"{key}.dmid"), dark_bot=P((0.2, 0.42), f"{key}.dbot"),
                      dark_floor=P((0.18, 0.4), f"{key}.dfl"), reflect=P((0.45, 0.75), f"{key}.refl"), scale=P((0.5, 0.75), f"{key}.scale"),
                      yaw_mid=P((6.0, 24.0), f"{key}.yawm"), yaw_swing=P((15.0, 38.0), f"{key}.yaws"), swing_period=P((10.0, 18.0), f"{key}.swp"),
                      eye_x=P((0.15, 0.5), f"{key}.ex"), eye_dx=P((0.001, 0.006), f"{key}.edx"), eye_y=P((0.35, 0.65), f"{key}.ey"),
                      eye_z=P((2.9, 3.7), f"{key}.ez"), dolly=P((0.004, 0.012), f"{key}.dol"), fov=P((28.0, 36.0), f"{key}.fov"),
                      light_amp=P((0.8, 1.6), f"{key}.lamp"), light_period=P((12.0, 22.0), f"{key}.lper"), key_gain=P((1.0, 1.3), f"{key}.kgain"),
                      glow_y=P((0.45, 0.65), f"{key}.gy"), target_y=P((0.4, 0.62), f"{key}.ty"))


def draw_caption(key: str, accents: list) -> CaptionStyle:
    fonts = sorted(p.stem for p in font_paths())
    dark = P((0.45, 0.7), f"{key}.dark")
    a = accents[int(P((0, max(len(accents) - 1, 0)), f"{key}.ca", integer=True))]
    b = accents[int(P((0, max(len(accents) - 1, 0)), f"{key}.cb", integer=True))]
    return CaptionStyle(font=fonts[int(P((0, len(fonts) - 1), f"{key}.font", integer=True))], px=P((110, 150), f"{key}.px", integer=True),
                        stroke=P((6, 12), f"{key}.stroke", integer=True), colors=(tuple(dark * x for x in a), tuple(P((0.4, 0.65), f"{key}.dark2") * x for x in b)),
                        sep=[" ", "  ", " - "][int(P((0, 2), f"{key}.sep", integer=True))])


def log_genome(log: ParamLog, path: str, spec: G.Spec, g: dict) -> None:
    for p in spec.params:
        log.record(f"{path}/genome/{p.name}", g[p.name])


def pick_genome(spec: G.Spec, node: Node, hist: np.ndarray, restrict: dict | None, log: ParamLog, k: int = CAND_K) -> dict:
    g, _d = choose(spec, node.rng, hist, restrict, k)
    log_genome(log, node.path, spec, g)
    return g


def plan_stage(tree: SeedTree, store: GenomeStore | None, log: ParamLog) -> dict:
    node = tree.node("video/stage")
    hist = store.history("stage", "*", "stage", STAGE_SPEC) if store else np.zeros((0, STAGE_SPEC.dim))
    return pick_genome(STAGE_SPEC, node, hist, None, log)


def plan_block(tree: SeedTree, k: int, letter: str, word: str, grammar: str, stage_g: dict, store: GenomeStore | None, log: ParamLog,
               bpm: float, fp_fn=None, notes=None, timeline: Timeline | None = None, build_as: str | None = None) -> BlockPlan:
    base = f"video/block/{k}"
    nodes = {n: f"{base}/{n}" for n in ("object", "letter_upper", "letter_lower", "camera", "motion", "layout", "look", "macro", "caption")}
    hist = (lambda kind, w, gname, spec: store.history(kind, w, gname, spec)) if store else (lambda kind, w, gname, spec: np.zeros((0, spec.dim)))
    pal_node = tree.node(f"{base}/palette")
    with build_context(pal_node, log):
        pal = palette(stage_g)
    camera_g = pick_genome(CAMERA_SPEC, tree.node(nodes["camera"]), hist("camera", "*", "camera", CAMERA_SPEC), None, log)
    # letters: fonts that read as the letter in BOTH cases, colours from the stage's accents
    lspec = letter_spec()
    up_c, lo_c = letter.upper(), letter.lower()
    ok_lo = {p.stem for p in legible_fonts(lo_c)}
    fonts = [p.stem for p in legible_fonts(up_c) if p.stem in ok_lo] or [p.stem for p in font_paths()]
    accent_h = [colorsys.rgb_to_hsv(*c)[0] for c in pal["accents"]]
    with build_context(tree.node(f"{base}/letters"), log):
        spread = P((0.02, 0.035), "accent.spread")
    arcs = [(h - spread, h + spread) for h in accent_h]
    restrict = {"font": fonts, "tint_h": P.hue(arcs, "tint_h")}
    chosen = []
    for which in ("letter_upper", "letter_lower"):
        h = hist("letter", letter, "letter", lspec)
        for g_prev in chosen:
            h = np.vstack([h, G.encode(lspec, g_prev)[None, :]])
        node = tree.node(nodes[which])
        for _ in range(TRIES_LETTER):
            g, _d = choose(lspec, node.rng, h, restrict, CAND_K)
            tint = hex_of(colorsys.hsv_to_rgb(g["tint_h"], g["tint_s"], g["tint_v"]))
            if delta_e_hex(tint, hex_of(pal["mid"])) >= MIN_ACCENT_DE:
                break
        log_genome(log, node.path, lspec, g)
        chosen.append(g)
    # the object: maximin + perceptual-hash check (redraw once when it looks like an earlier one)
    gr = GRAMMARS[grammar]
    onode = tree.node(nodes["object"])
    oh = hist("object", word, grammar, gr.spec)
    og, _ = choose(gr.spec, onode.rng, oh, gr.restrict(build_as or word), CAND_K)
    ohash = None
    if fp_fn is not None:
        known = store.hashes("object", word) if store else []
        for attempt in range(2):
            ohash = fp_fn(og)
            if not too_similar(ohash, known) or attempt == 1:
                break
            if notes is not None:
                notes.append(f"object {word}: hash too close to an earlier one, redrawn")
            og, _ = choose(gr.spec, onode.rng, oh, gr.restrict(build_as or word), CAND_K_HERO)
    log_genome(log, onode.path, gr.spec, og)
    # motion, layout, look, macro, caption: all sampled from their own nodes
    # motion: one genome per entity (no two letters share motion parameters), maximin against the registry history
    mnode = tree.node(nodes["motion"])
    mh = hist("motion", "*", "motion", MOTION_SPEC)
    mgs = {}
    for who in ("up", "lo", "obj"):
        n = mnode.child(who)
        h = mh
        for g_prev in mgs.values():
            h = np.vstack([h, G.encode(MOTION_SPEC, g_prev)[None, :]])
        mgs[who] = pick_genome(MOTION_SPEC, n, h, None, log)
    enter, idle, actions = {}, {}, {}
    for who, mg in mgs.items():
        enter[who], idle[who], actions[who] = styles_from_genome(mg)
    with build_context(mnode.child("oneshots"), log):
        enter["cap"], enter["wipe"] = draw_enter("cap", "pop"), draw_enter("wipe", "pop")
    action = actions["obj"]
    with build_context(tree.node(nodes["layout"]), log):
        layout = draw_layout("layout")
        timeline = timeline or draw_timeline("timeline")
    with build_context(tree.node(nodes["look"]), log):
        look = draw_look("look")
    with build_context(tree.node(nodes["macro"]), log):
        macro = draw_macro("macro")
    with build_context(tree.node(nodes["caption"]), log):
        caption = draw_caption("caption", pal["accents"])
    return BlockPlan(k, letter, word, grammar, bpm, nodes, stage_g, camera_g, chosen[0], chosen[1], og, layout, timeline, look, enter, idle, action,
                     macro, caption, mgs, ohash, notes or [], build_as or word)


def commit_plan(store: GenomeStore, plan: BlockPlan, video: str = "") -> None:
    """Persist the genomes the video actually used (so the next video avoids them)."""
    lspec = letter_spec()
    store.add("stage", "*", "stage", STAGE_SPEC, plan.stage_g, None, video)
    store.add("camera", "*", "camera", CAMERA_SPEC, plan.camera_g, None, video)
    store.add("letter", plan.letter, "letter", lspec, plan.upper_g, None, video)
    store.add("letter", plan.letter, "letter", lspec, plan.lower_g, None, video)
    for who in ("up", "lo", "obj"):
        store.add("motion", "*", "motion", MOTION_SPEC, plan.motion_g[who], None, video)
    store.add("object", plan.word, plan.grammar, GRAMMARS[plan.grammar].spec, plan.obj_g, plan.obj_hash, video)


__all__ = ["BEAT_Q", "BlockPlan", "commit_plan", "plan_block", "plan_stage"]
