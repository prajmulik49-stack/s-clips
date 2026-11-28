"""The make planner (derived spec §16.2): ONE seeded np.random.Generator(PCG64), drawn in a fixed order:
intro variant → cast → choreography seeds → voice lines → theme → per-letter (word, font, colours, background,
entrance, object, stock clip) → interlude letters. Plus the segment timeline built from the MusicMap and the
variety gate against the last runs.

Timeline rules: letter lands when it is SUNG (±1 frame), the object pops on the sung word, wipes/confetti sit on
downbeats, blocks tile the song exactly, gaps become chorus interludes, the last bars are the outro.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from engine.assets.letters import sprite_path
from engine.compose.block import BlockSpec
from engine.compose.cast import KidSpec, generate_cast
from engine.compose.show import IntroPlan, outro_times, plan_intro
from engine.config import ROOT
from engine.make import registry, variety
from engine.models import load_backgrounds, load_fonts
from engine.music.analysis import MusicMap

FPS = 30
DROP = 9
NEVER = 10**7
THEMES = ("animals", "food", "vehicles", "any")
THEME_CATS = {"animals": {"animal"}, "food": {"food"}, "vehicles": {"vehicle"}, "any": None}


@dataclass
class Segment:
    kind: str                     # intro | block | chorus | outro
    f0: int
    f1: int
    payload: object = None

    @property
    def n(self) -> int:
        return self.f1 - self.f0


@dataclass
class MakePlan:
    seed: int
    song_path: str
    song_sha: str
    song_name: str
    duration: float
    n_frames: int
    cast: list[KidSpec]
    intro: IntroPlan
    outro: dict
    theme: str
    palette_ids: list[str]
    segments: list[Segment]
    words: list[str]
    free_words: list[str]
    seeds: dict
    credits: list[str]
    warnings: list[str] = field(default_factory=list)
    beat_events: list[tuple[str, float]] = field(default_factory=list)
    stock_used: list[str] = field(default_factory=list)      # 'src:id' of every clip shown in this video
    block_log: list[dict] = field(default_factory=list)      # per block: font/plate/object/colour (the variety ledger)

    @property
    def cast_key(self) -> str:
        return "|".join(k.key for k in self.cast)

    @property
    def palette_key(self) -> str:
        return "|".join(sorted(self.palette_ids))


# ───────────────────────── helpers ─────────────────────────
def fr(t: float) -> int:
    return int(round(t * FPS))


def nearest_downbeat(mm: MusicMap, t: float) -> float:
    bm = mm.beatmap
    return float(bm.bar_time(round(float(bm.bar_pos(t)))))


def nearest_beat_time(mm: MusicMap, t: float) -> float:
    bm = mm.beatmap
    return float(bm.time_of_beat(round(float(bm.beat_pos(t)))))


def word_time(mm: MusicMap, blk) -> float:
    """Start of the sung object word (last 1–2 tokens inside the block's 'X is for Y' span)."""
    n = max(len(re.findall(r"[a-z0-9]+", blk.word.lower())), 1)
    if blk.l1_span is None:
        return blk.start_s + 0.9
    toks = [w for w in mm.words if w["s"] >= blk.l1_span.start_s - 0.05 and w["e"] <= blk.l1_span.end_s + 0.05]
    if len(toks) >= n:
        return float(toks[-n]["s"])
    return float(blk.l1_span.end_s - 0.45)


def usable_fonts(letter: str) -> list[str]:
    fonts = load_fonts(ROOT / "catalog/fonts.yaml").fonts
    out = []
    for f in fonts:
        ok = all(sprite_path(f.id, g, "front").exists() and f.legible.get(g, True) for g in (letter.upper(), letter.lower()))
        if ok:
            out.append(f.id)
    return out


def built_words() -> dict[str, dict]:
    words = {w["id"]: w for w in yaml.safe_load((ROOT / "catalog/words.yaml").read_text("utf-8"))["words"]}
    return {i: w for i, w in words.items() if (ROOT / "assets/objects" / i / "meta.json").exists()}


def word_id(letter: str, word: str) -> str:
    return f"{letter.lower()}_{word.replace(' ', '_').replace('-', '_')}"


def credits_for(object_ids: list[str]) -> list[str]:
    """Licence lines for the fonts/emoji and for every 3D model actually shown (variants carry their own source.json)."""
    out = ["Fonts: SIL OFL 1.1 (Nunito, Lilita One, Rubik, Paytone One, Fredoka, Baloo 2, Andika)",
           "Emoji art: Google Noto Emoji (Apache-2.0)"]
    cp = ROOT / "assets/models/credits.json"
    base_credits = json.loads(cp.read_text("utf-8")) if cp.exists() else {}
    words = {w["id"]: w["word"] for w in yaml.safe_load((ROOT / "catalog/words.yaml").read_text("utf-8"))["words"]}
    seen = set()
    for oid in object_ids:
        src = ROOT / "assets/objects" / oid / "source.json"
        if src.exists():
            c = json.loads(src.read_text("utf-8"))
            line = f"3D model '{c['title']}' by {c.get('creator')} ({c.get('licence')}) via Poly Pizza"
        else:
            c = next((x for x in base_credits.values() if x.get("word") == words.get(oid)), None)
            if c is None:
                continue
            line = f"3D model '{c['title']}' by {c.get('creator')} ({c.get('licence')}) via Poly Pizza"
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


# ───────────────────────── block schedule ─────────────────────────
def block_spec(mm: MusicMap, blk, s: float, e: float, first: bool, ch: dict, stock: str | None,
               rng_seed: int) -> tuple[BlockSpec, int, list[tuple[str, float]]]:
    """Real-time schedule for one block interval [s, e). Returns (spec, n_frames, beat-critical events)."""
    bm = mm.beatmap
    fs, fe = fr(s), fr(e)
    n = fe - fs
    t_sung = blk.start_s
    up2 = -DROP if first else fr(t_sung) - DROP - fs                  # lands exactly when the letter is sung
    land_up = up2 + DROP
    tw = word_time(mm, blk)
    obj2 = int(max(fr(tw) - fs, land_up + 6))
    mid = nearest_beat_time(mm, t_sung + 0.5 * (tw - t_sung))
    low_land = max(fr(mid) - fs, land_up + 4)
    low = low_land - DROP
    # confetti: the first BEAT after the object has popped (trio complete)
    bp_obj = float(bm.beat_pos(tw)) + 6.0 / FPS / max(float(bm.ibi_at(tw)), 1e-6)
    conf_t = float(bm.time_of_beat(np.ceil(bp_obj)))
    confetti = max(fr(conf_t) - fs, obj2 + 6)
    wipe = NEVER
    events: list[tuple[str, float]] = []
    if stock is not None:
        # EVERY character is followed by its stock footage. The wipe lands on a BEAT after the object has popped
        # (the song sings letter + word in ~4 s, so a downbeat rarely leaves room) and leaves ~1.5 s of footage
        # (never less than 0.9 s); the object/caption is visible >= 0.6 s first.
        beats_t: list[float] = []
        for after_obj, foot_min in ((18, 27), (14, 24), (10, 21), (6, 18), (4, 15)):   # widen until a beat fits
            beats_t = [float(t) for t in bm.beats if fs + obj2 + after_obj <= fr(float(t)) <= fe - foot_min]
            if beats_t:
                break
        if beats_t:
            target = fe - 45
            wt = min(beats_t, key=lambda t: (abs(fr(t) - target), t))
            wipe = fr(wt) - fs
            events.append(("wipe", wt))
    ca, cb = fs / FPS, fe / FPS
    k = [t - ca for t, _, kd in mm.onsets if ca <= t < cb for kd in [kd] if kd == "kick"] if False else \
        [t - ca for (t, st, kd) in mm.onsets if ca <= t < cb and kd == "kick" and st > 0.9]
    sn = [t - ca for (t, st, kd) in mm.onsets if ca <= t < cb and kd == "snare" and st > 0.9]
    en = mm.energy[int(ca * 30): int(cb * 30) + 2]
    sched = {"up2": up2, "low": low, "obj2": obj2, "confetti": confetti, "cap2": obj2 + 12, "wipe": wipe, "cam": confetti}
    spec = BlockSpec(letter=blk.letter, word=blk.word, word_id=ch["word_id"], font=ch["font"],
                     upper_color=ch["upper"], lower_color=ch["lower"], background=ch["bg"],
                     caption_colors=ch["caption"], object_entrance=ch["entrance"], object_action=ch["action"],
                     object_face=ch["face"], seed=rng_seed, bars=2, stock_path=stock, sched=sched,
                     bg_hue=ch.get("bg_hue", 0.0), object_hue=ch.get("obj_hue", 0.0),
                     energy=np.asarray(en, np.float32), kicks=tuple(k), snares=tuple(sn), first_block=first)
    return spec, n, events


# ───────────────────────── main planner ─────────────────────────
def draw_plan(mm: MusicMap, seed: int, cast_mode: str = "mixed", theme: str = "any", pins: dict | None = None,
              log=print, stock=None, history: list[dict] | None = None) -> MakePlan:
    """``history`` = recent registry rows (their ``blocks``): the planner steers away from what the last videos used
    for the same letter. None (explicit ``--seed``) = no steering, so a seed always rebuilds the same plan."""
    rng = np.random.Generator(np.random.PCG64(seed))
    ledger = variety.Ledger(history or [])
    warns: list[str] = []
    # 1-2) intro variant (+ its voice line), cast
    intro = plan_intro(rng, mm, log=log)
    cast = generate_cast(rng, None, cast_mode)
    # 3) choreography seeds
    seeds = {k: int(rng.integers(1, 2**31 - 1)) for k in ("intro", "chorus", "outro", "block")}
    # 4) outro line + times
    ot = outro_times(mm, 0.0)
    from engine.audio.voice import pick_line
    out_line = pick_line(rng, "outro", ot["bar_s"], log=log)
    # 5) theme + palettes
    if theme not in THEMES:
        theme = "any"
    run_pal = variety.run_palette(rng)                 # run-wide colours (intro/title/confetti are seeded too)
    bgs = [b.id for b in load_backgrounds(ROOT / "catalog/backgrounds.yaml").backgrounds]
    bg_cols = {b.id: b.sky_bottom for b in load_backgrounds(ROOT / "catalog/backgrounds.yaml").backgrounds}
    built = built_words()

    # timeline anchors
    T1 = intro.T1
    blocks = sorted(mm.blocks, key=lambda b: (b.pass_index, b.start_s))
    lyric_mode = bool(blocks)
    if not lyric_mode:
        warns.append("no lyrics: planner picks words and places blocks on a bar grid")
        blocks = _grid_blocks(mm, rng, T1, theme, pins or {}, built, ot)
    if pins and lyric_mode:
        warns.append("--pin ignored: the song's lyrics define the words")

    segs: list[Segment] = [Segment("intro", 0, fr(T1), intro)]
    outro_t0 = ot["t_out0"] if ot["t_out0"] is not None else mm.duration - 4 * ot["bar_s"]
    cursor = T1
    prev_font = prev_bg = prev_hue = None
    first_pass: dict[str, dict] = {}
    block_log: list[dict] = []
    used_objs: set[str] = set()
    words_used: list[str] = []
    stock_seen: set[str] = set()
    free_words: list[str] = [] if lyric_mode else [b.word for b in blocks]
    medlen = float(np.median([b.end_s - b.start_s for b in blocks])) if blocks else 4.0
    beat_events: list[tuple[str, float]] = list(intro_events(intro))
    starts: list[float] = []
    for i, b in enumerate(blocks):
        s = T1 if i == 0 else b.start_s - DROP / FPS
        starts.append(s)
    for i, b in enumerate(blocks):
        wid = word_id(b.letter, b.word)
        w = built.get(wid)
        fonts = usable_fonts(b.letter)
        if w is None or not fonts:
            warns.append(f"skipped block {b.letter}:{b.word} (missing {'object' if w is None else 'font sprites'})")
            continue
        s = starts[i]
        nxt = starts[i + 1] if i + 1 < len(blocks) else outro_t0
        e = min(nxt, s + 1.4 * medlen) if i + 1 < len(blocks) and blocks[i + 1].pass_index == b.pass_index else \
            min(nxt, s + 1.4 * medlen)
        if e - s < 1.2:
            continue
        if s > cursor + 1e-6 and (s - cursor) >= 1.0 * ot["bar_s"]:                        # gap → chorus interlude
            segs += _interlude(mm, rng, cursor, s, seeds, bgs, bg_cols)
        elif s > cursor + 1e-6:
            if segs and segs[-1].kind == "block":                                          # tiny gap: extend previous
                segs[-1].f1 = fr(s)
        # choices (fixed draw order per block). Avoid, in this order of importance: the first pass of this letter in
        # THIS video, the previous block, what the last videos used for this letter.
        word_ok = w
        stock_path, _credit, _key = stock.pick(wid, word_ok, rng, stock_seen) if stock is not None else (None, "", "")
        here = first_pass.setdefault(b.letter, {})
        font = variety.pick_avoiding(rng, fonts, {here.get("font")}, {prev_font}, ledger.recent(b.letter, "font"))
        if i == 0:
            bg, bg_hue = "sky_blue", 0.0                                  # continues the intro's plate
        else:
            bg = variety.pick_avoiding(rng, bgs, {here.get("bg")}, {prev_bg}, ledger.recent(b.letter, "bg"))
            bg_hue = variety.plate_hue(rng)
        bg_hex = variety.shift_hex(bg_cols[bg], bg_hue) if bg_hue else bg_cols[bg]
        upper, lower, cap = variety.block_colors(rng, bg_hex, prev_hue, ledger.recent_hues(b.letter))
        variants = variety.object_variants(wid) or [wid]
        obj = variety.pick_avoiding(rng, variants, {here.get("obj")}, ledger.recent(b.letter, "obj"))
        obj_hue = variety.object_hue(rng, w["word"])
        entrance = "pop" if rng.random() < 0.5 else "drop"
        action = w["object_action"] if rng.random() < 0.5 else variety.ACTIONS[int(rng.integers(0, len(variety.ACTIONS)))]
        ch = {"word_id": obj, "font": font, "upper": upper, "lower": lower, "bg": bg, "bg_hue": bg_hue,
              "obj_hue": obj_hue, "entrance": entrance, "caption": cap, "action": action, "face": w["object_face"]}
        spec, n, evs = block_spec(mm, b, s, e, i == 0, ch, stock_path, int(rng.integers(1, 2**31 - 1)))
        segs.append(Segment("block", fr(s), fr(s) + n, spec))
        beat_events += evs
        words_used.append(b.word)
        here.update(font=font, bg=bg, obj=obj)
        block_log.append({"letter": b.letter, "pass": b.pass_index, "font": font, "bg": bg, "bg_hue": round(bg_hue),
                          "obj": obj, "obj_hue": round(obj_hue), "upper": upper, "stock": _key or None})
        used_objs.add(obj)
        prev_font, prev_bg, prev_hue = font, bg, variety.hue_of(upper)
        cursor = e
    # trailing interlude before the outro
    if outro_t0 - cursor >= 1.0 * ot["bar_s"]:
        segs += _interlude(mm, rng, cursor, outro_t0, seeds, bgs, bg_cols)
    elif segs and segs[-1].kind == "block":
        segs[-1].f1 = fr(outro_t0)
    segs.append(Segment("outro", fr(outro_t0), fr(mm.duration), {"t0": outro_t0, "line": out_line, "times": ot,
                                                                 "bg": _pick(rng, bgs), "seed": seeds["outro"]}))
    beat_events += [("outro-goodbye", ot["bye_t"]), ("outro-subscribe", ot["sub_t"]), ("outro-hold", ot["hold_t"])]
    # tile exactly
    segs.sort(key=lambda s_: s_.f0)
    for a, b2 in zip(segs[:-1], segs[1:], strict=True):
        a.f1 = b2.f0
    segs[-1].f1 = fr(mm.duration)
    segs = [s_ for s_ in segs if s_.f1 > s_.f0]
    return MakePlan(seed=seed, song_path=mm.path, song_sha=mm.sha, song_name=Path(mm.path).name,
                    duration=mm.duration, n_frames=fr(mm.duration), cast=cast, intro=intro,
                    outro={"line": out_line, "times": ot}, theme=theme, palette_ids=run_pal,
                    segments=segs, words=words_used, free_words=free_words, seeds=seeds,
                    credits=credits_for(sorted(used_objs)), warnings=warns,
                    beat_events=beat_events, stock_used=sorted(stock_seen), block_log=block_log)


def _pick(rng: np.random.Generator, seq):
    return seq[int(rng.integers(0, len(seq)))]


def intro_events(intro: IntroPlan) -> list[tuple[str, float]]:
    return [("intro-title", intro.title_t), ("intro-freeze", intro.freeze_t), ("intro-A-lands", intro.T1)]


def _interlude(mm: MusicMap, rng: np.random.Generator, t0: float, t1: float, seeds: dict, bgs: list[str],
               bg_cols: dict) -> list[Segment]:
    """Fill [t0, t1) with chorus scenes: the A–Z recital gets its own segment (the named letter pops on every
    word); the rest is chunked at downbeats (<= 8 bars) so letters, plate and formation keep changing."""
    bm = mm.beatmap
    cuts = [t0]
    if mm.recital and t0 < mm.recital[1] and mm.recital[0] < t1:
        rs = max(nearest_downbeat(mm, mm.recital[0]), t0)
        re_ = min(nearest_downbeat(mm, mm.recital[1] + 0.4), t1)
        for c in (rs, re_):
            if t0 + bm.bar_seconds_at(t0) < c < t1 - bm.bar_seconds_at(t1 - 1.0):
                cuts.append(c)
    cuts = sorted(set(cuts)) + [t1]
    spans: list[tuple[float, float]] = []
    for a_, b_ in zip(cuts[:-1], cuts[1:], strict=True):
        k = max(1, int(round(float(bm.bar_pos(b_) - bm.bar_pos(a_)) / 8.0)))
        edges = [a_] + [float(bm.bar_time(round(float(bm.bar_pos(a_)) + (float(bm.bar_pos(b_)) - float(bm.bar_pos(a_)))
                                                * i / k))) for i in range(1, k)] + [b_]
        spans += list(zip(edges[:-1], edges[1:], strict=True))
    out: list[Segment] = []
    for a_, b_ in spans:
        if b_ - a_ < 0.5:
            continue
        glyphs = "".join(sorted(rng.choice(list("ABCDEFGHIJKLMNOPRSTW"), 4, replace=False)))
        rec = None
        if mm.recital and a_ < mm.recital[1] - 1.0 and b_ > mm.recital[0] + 1.0:
            from engine.timeline.analyze import LETTER_NAMES, _norm
            rec = [(w["s"], LETTER_NAMES[_norm(w["text"])]) for w in mm.words
                   if a_ - 0.1 <= w["s"] <= b_ + 0.1 and mm.recital[0] - 0.1 <= w["s"] <= mm.recital[1] + 0.1
                   and _norm(w["text"]) in LETTER_NAMES]
        out.append(Segment("chorus", fr(a_), fr(b_), {"t0": a_, "t1": b_, "glyphs": glyphs, "bg": _pick(rng, bgs),
                                                      "seed": int(rng.integers(1, 2**31 - 1)), "recital": rec}))
    return out


def _grid_blocks(mm: MusicMap, rng, T1: float, theme: str, pins: dict, built: dict, ot: dict):
    """Lyric-free: one 2-bar block per letter from the first downbeat after the intro."""
    from engine.models import TimelineBlock
    bm = mm.beatmap
    cats = THEME_CATS.get(theme)
    by_letter: dict[str, list[dict]] = {}
    for w in built.values():
        if cats is None or w["category"] in cats:
            by_letter.setdefault(w["letter"], []).append(w)
    if not by_letter:
        by_letter = {}
        for w in built.values():
            by_letter.setdefault(w["letter"], []).append(w)
    out, bar = [], float(np.round(bm.bar_pos(T1)))
    for L in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        pool = by_letter.get(L, [])
        pin = pins.get(L)
        w = next((x for x in built.values() if x["word"] == pin and x["letter"] == L), None) if pin else None
        if w is None and pool:
            w = pool[int(rng.integers(0, len(pool)))]
        if w is None:
            continue
        t0, t1 = float(bm.bar_time(bar)), float(bm.bar_time(bar + 2))
        if t1 > ot["t_out0"]:
            break
        out.append(TimelineBlock(letter=L, word=w["word"], pass_index=0, start_s=t0 + 0.3, end_s=t1, source="grid"))
        bar += 2
    return out


def history_key(plan: MakePlan) -> dict:
    return {"song_sha": plan.song_sha, "intro_variant": plan.intro.variant, "cast_key": plan.cast_key,
            "palette_key": plan.palette_key, "free_words": plan.free_words}


def plan_with_gate(mm: MusicMap, seed: int, cast_mode: str, theme: str, pins: dict | None,
                   history: list[dict] | None = None, tries: int = 20, log=print, stock=None) -> tuple[MakePlan, int, list[str]]:
    """Draw a plan; if it violates the variety gate re-draw with derived seeds (≤ 20), then relax the least
    important constraint first. Returns (plan, seed_used, relaxed constraint names)."""
    history = registry.last_runs(10) if history is None else history
    relax_order = ["song_and_intro", "word_overlap", "cast_and_palette"]          # least → most important
    plan = draw_plan(mm, seed, cast_mode, theme, pins, log=log, stock=stock, history=history)
    if not history:
        return plan, seed, []
    relaxed: list[str] = []
    cur = seed
    for attempt in range(tries + 1):
        v = registry.violations(history_key(plan), history)
        active = {k: x for k, x in v.items() if k not in relaxed}
        if not any(active.values()):
            return plan, cur, relaxed
        if attempt == tries:
            break
        cur = int((seed * 6364136223846793005 + 1442695040888963407 * (attempt + 1)) % (2**62))
        plan = draw_plan(mm, cur, cast_mode, theme, pins, log=lambda *a: None, stock=stock, history=history)
    for name in relax_order:                                               # tries exhausted → relax progressively
        relaxed.append(name)
        v = registry.violations(history_key(plan), history)
        if not any(x for k, x in v.items() if k not in relaxed):
            break
    log(f"warning: variety gate relaxed after {tries} re-draws: {', '.join(relaxed)}")
    return plan, cur, relaxed
