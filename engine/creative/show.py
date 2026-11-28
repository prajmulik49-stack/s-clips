"""Show compositor (spec v3 M4): turns a song into a frame-exact timeline of segments and renders them live.

    dance (intro, with title)  ->  letter blocks, one per sung "X is for Y" line  ->  dance (A-Z recital / gaps)  ->  ...  ->  dance (outro)

Every segment boundary is a frame number on the song's real clock (``Slot.f0`` / ``f1``), so picture and audio never drift. Only one
segment's meshes live in memory at a time. The stage genome changes every few blocks (sampled group size) so a video is not one
backdrop; each block and dance scene draws its own camera, look, motion and caption genomes from its seed-tree node."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import catalog.grammars.animal_toy  # noqa: F401
import catalog.grammars.fruit_round  # noqa: F401
import catalog.grammars.generic_toy  # noqa: F401
import catalog.grammars.object_lathe  # noqa: F401
import catalog.grammars.vehicle  # noqa: F401
from engine.core.consts import CAND_K, FPS, MIN_DANCE_FRAMES, MIN_LYRIC_LETTERS
from engine.core.params import P, build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog
from engine.creative.block import Block3D
from engine.creative.dance_scene import DanceScene
from engine.creative.director import plan_block
from engine.creative.schedule import Slot, schedule_blocks
from engine.creative.stage import STAGE_SPEC
from engine.lexicon import Lexicon, load_lexicon
from engine.music.lyrics import LyricBlock, find_lyric_blocks, grid_blocks
from engine.render.gl import GL
from engine.render.toy import ToyRenderer
from engine.unique.store import choose


@dataclass
class Segment:
    kind: str                     # dance | block
    f0: int
    f1: int
    slot: Slot | None = None
    title: str = ""
    key: str = ""
    stage_idx: int = 0

    @property
    def n(self) -> int:
        return self.f1 - self.f0


class Show:
    def __init__(self, mm, seed: int, lex: Lexicon | None = None, log: ParamLog | None = None, store=None):
        self.mm, self.tree, self.log = mm, SeedTree(seed), log if log is not None else ParamLog()
        self.lex = lex or load_lexicon()
        self.store = store
        words = [w for w in mm.words]
        self.lyrics: list[LyricBlock] = find_lyric_blocks(words, self.lex) if words else []
        self.lyric_mode = len({b.letter for b in self.lyrics}) >= MIN_LYRIC_LETTERS
        if not self.lyric_mode:
            self.lyrics = grid_blocks(mm.beatmap, self.lex, self.tree.node("video/grid").rng)
        self.slots = schedule_blocks(self.lyrics, mm.beatmap, self.tree, self.log)
        self.total_frames = int(round(mm.duration * FPS))
        with build_context(self.tree.node("video/stagegroup"), self.log):
            self.group = P((3, 6), "blocks_per_stage", integer=True)
        self.stage_gs: dict[int, dict] = {}
        self.segments = self._segments()

    # ── planning ────────────────────────────────────────────────────────────
    def stage_genome(self, idx: int) -> dict:
        if idx not in self.stage_gs:
            node = self.tree.node(f"video/stage{idx}")
            hist = np.zeros((0, STAGE_SPEC.dim))
            if self.stage_gs:
                from engine.unique import genome as G
                hist = np.stack([G.encode(STAGE_SPEC, g) for g in self.stage_gs.values()])
            g, _d = choose(STAGE_SPEC, node.rng, hist, None, CAND_K)
            from engine.creative.director import log_genome
            log_genome(self.log, node.path, STAGE_SPEC, g)
            self.stage_gs[idx] = g
        return self.stage_gs[idx]

    def _segments(self) -> list[Segment]:
        segs: list[Segment] = []
        cur = 0
        for k, s in enumerate(self.slots):
            if s.f0 - cur >= MIN_DANCE_FRAMES:
                segs.append(Segment("dance", cur, s.f0, title="A B C" if not segs else "", key=f"video/dance{len(segs)}", stage_idx=k // self.group))
            elif s.f0 > cur and segs:
                segs[-1].f1 = s.f0
            segs.append(Segment("block", s.f0, s.f1, slot=s, stage_idx=k // self.group))
            cur = s.f1
        if self.total_frames - cur >= MIN_DANCE_FRAMES:
            segs.append(Segment("dance", cur, self.total_frames, key=f"video/dance{len(segs)}", stage_idx=len(self.slots) // self.group))
        return segs

    def block_plan(self, seg: Segment, tr: ToyRenderer, ga: GL):
        s = seg.slot
        from engine.geom.grammar import GRAMMARS
        from engine.render.objects3d import fingerprint_object
        ent = s.lyric.entry
        gr = GRAMMARS[ent.grammar]

        def fp(genome):
            return fingerprint_object(ga, tr, gr, genome, ent.word)
        return plan_block(self.tree, s.k, s.lyric.letter, ent.word, ent.grammar, self.stage_genome(seg.stage_idx), self.store, self.log, s.bpm,
                          fp_fn=fp, timeline=s.timeline)

    # ── rendering ───────────────────────────────────────────────────────────
    def renderer(self, seg: Segment, tr: ToyRenderer, ga: GL, gb: GL):
        """Build the renderer for one segment (caller releases it)."""
        if seg.kind == "block":
            return Block3D(tr, self.block_plan(seg, tr, ga), self.tree, self.log, ga, gb)
        return DanceScene(tr, self.tree, self.log, ga, gb, self.mm, self.stage_genome(seg.stage_idx), seg.f0, seg.f1, key=seg.key, title=seg.title)

    def frames(self, tr: ToyRenderer, ga: GL, gb: GL, f_from: int = 0, f_to: int | None = None):
        """Yield ``(frame_number, nv12 buffer)`` for the requested absolute range, one segment's renderer alive at a time."""
        f_to = self.total_frames if f_to is None else f_to
        for seg in self.segments:
            if seg.f1 <= f_from or seg.f0 >= f_to:
                continue
            r = self.renderer(seg, tr, ga, gb)
            try:
                for f in range(max(seg.f0, f_from), min(seg.f1, f_to)):
                    yield f, r.render_nv12(f - seg.f0)
            finally:
                r.release()

    def describe(self) -> list[str]:
        out = []
        for sg in self.segments:
            if sg.kind == "block":
                ln = sg.slot.lyric
                out.append(f"{sg.f0:6d}-{sg.f1:6d} block {ln.letter} {ln.word} ({ln.entry.grammar}{'' if ln.entry.known else ', unknown word'})")
            else:
                out.append(f"{sg.f0:6d}-{sg.f1:6d} dance {sg.title or ''}")
        return out


__all__ = ["Segment", "Show"]
