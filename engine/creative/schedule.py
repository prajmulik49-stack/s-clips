"""Block schedule (spec v3 M4): places every lyric block on the real beat map. Each hit (capital, lowercase, object, caption, wipe)
lands on the beat nearest to the sung event (letter name, "is", the object word, the sound words); a block starts a sampled
fraction of a beat before its capital's hit so the drop-in is heard as "on the beat"; blocks of one pass tile the timeline
exactly (frame ``f1`` of block k = frame ``f0`` of block k+1), so the video never drifts from the audio."""
from __future__ import annotations

from dataclasses import dataclass

from engine.core.consts import BEAT_Q, EPS, FPS, MIN_BLOCK_BEATS, SEC_PER_MIN
from engine.core.params import P, build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog
from engine.creative.director import Timeline
from engine.music.beatmap import BeatMap
from engine.music.lyrics import LyricBlock

MIN_SPAN = 1                    # minimum beats between consecutive hits


@dataclass
class Slot:
    k: int
    lyric: LyricBlock
    f0: int                      # absolute first frame
    f1: int                      # absolute end frame (exclusive)
    t0: float
    bpm: float
    timeline: Timeline
    beats: dict                  # beat index of each hit (for the on-beat QA)

    @property
    def n(self) -> int:
        return self.f1 - self.f0


def _frame(t: float) -> int:
    return int(round(t * FPS))


def _spread(a: int, b: int, n: int) -> list[int]:
    return [int(round(a + (b - a) * i / max(n - 1, 1))) for i in range(n)]


def _hit_beats(bm: BeatMap, b: LyricBlock, last_beat: int, key: str) -> dict:
    """Integer beat index per hit. Every hit is the beat nearest its sung event, kept strictly ordered and inside the block."""
    near = lambda t: int(round(float(bm.beat_pos(t))))  # noqa: E731
    bu = near(b.t_letter)
    bl = max(near(b.t_is), bu + MIN_SPAN)
    bo = max(near(b.t_word), bl + MIN_SPAN)
    bc = max(bo + P((1, 2), f"{key}.cap", integer=True), near(b.t_word_end))
    bw = max(near(b.t_sfx) if b.t_sfx is not None else bc + P((2, 3), f"{key}.wipe", integer=True), bc + MIN_SPAN)
    hits = {"up": bu, "lo": bl, "obj": bo, "cap": bc, "wipe": bw}
    if hits["wipe"] + MIN_SPAN > last_beat:                         # a short block: spread the hits evenly instead
        span_end = max(last_beat - 1, bu + MIN_BLOCK_BEATS)
        hits = dict(zip(hits, _spread(bu, span_end, len(hits)), strict=True))
    return hits


def schedule_blocks(blocks: list[LyricBlock], bm: BeatMap, tree: SeedTree, log: ParamLog | None = None) -> list[Slot]:
    prelim = []
    for k, b in enumerate(blocks):
        with build_context(tree.node(f"video/block/{k}/schedule"), log):
            lead_q = P((2, 4), "lead", integer=True)
        bu = int(round(float(bm.beat_pos(b.t_letter))))
        t0 = float(bm.time_of_beat(bu - lead_q * BEAT_Q))
        prelim.append((t0, lead_q))
    slots: list[Slot] = []
    for k, b in enumerate(blocks):
        t0, _lead = prelim[k]
        same = k + 1 < len(blocks) and blocks[k + 1].pass_index == b.pass_index
        t1 = prelim[k + 1][0] if same else float(bm.time_of_beat(round(float(bm.beat_pos(b.t_end)))))
        f0, f1 = _frame(t0), _frame(t1)
        last_beat = int(round(float(bm.beat_pos(t1))))
        with build_context(tree.node(f"video/block/{k}/schedule"), log):
            hits = _hit_beats(bm, b, last_beat, "hit")
            wipe_len = P((1, 3), "wipe_len", integer=True)
        fr = {n: _frame(float(bm.time_of_beat(v))) - f0 for n, v in hits.items()}
        n = f1 - f0
        fr["wipe_len"] = max(1, min(int(round(wipe_len * BEAT_Q * FPS * SEC_PER_MIN / max(bm.tempo_at(t0), 1.0))), n - fr["wipe"] - 1))
        fr["n"] = n
        bpm = SEC_PER_MIN * (float(bm.beat_pos(t1)) - float(bm.beat_pos(t0))) / max(t1 - t0, EPS)
        tl = Timeline(up_q=0, lo_q=0, obj_q=0, cap_q=0, wipe_q=0, wipe_len_q=wipe_len, beats=last_beat - int(round(float(bm.beat_pos(t0)))), frames=fr)
        slots.append(Slot(k, b, f0, f1, t0, bpm, tl, hits))
    return slots


def hit_beat_errors(slot: Slot, bm: BeatMap) -> dict:
    """QA: distance in frames between each hit and the nearest real beat (target: well under one frame)."""
    return {n: abs(float(bm.beat_pos((slot.f0 + f) / FPS)) - round(float(bm.beat_pos((slot.f0 + f) / FPS)))) * bm.ibi_at(slot.t0) * FPS
            for n, f in slot.timeline.frames.items() if n in ("up", "lo", "obj", "cap", "wipe")}
