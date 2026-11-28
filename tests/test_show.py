"""M4: lexicon, lyric blocks, beat-exact schedule, procedural kids + dance, show timeline. GL tests skip without OpenGL 3.3."""
from pathlib import Path

import numpy as np
import pytest

import catalog.grammars.generic_toy  # noqa: F401
from engine.core.consts import FPS, POSE_LIMITS
from engine.core.params import build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog
from engine.creative.dance import draw_move, evaluate, formation, plan_choreo
from engine.creative.schedule import hit_beat_errors, schedule_blocks
from engine.lexicon import load_lexicon
from engine.music.analysis import MusicMap, Section
from engine.music.beatmap import BeatMap
from engine.music.lyrics import find_lyric_blocks, grid_blocks
from engine.render.gl import GL, GLUnavailableError, make_context
from engine.render.toy import ToyRenderer
from engine.unique import genome as G

MUSIC = sorted((Path(__file__).resolve().parent.parent / "music").glob("*.mp3"))


def tok(text, s, e=None):
    return {"text": text, "s": s, "e": e or s + 0.3, "p": 0.9}


def song_words(pairs, step=4.0, t0=2.0):
    """Synthetic whisper tokens: 'A is for apple crunch crunch' lines every ``step`` seconds."""
    out = []
    for i, (letter, word) in enumerate(pairs):
        t = t0 + i * step
        out += [tok(letter, t), tok("is", t + 0.6), tok("for", t + 1.0), tok(word, t + 1.6), tok("crunch", t + 2.4), tok("crunch", t + 2.8)]
    return out


def fake_mm(words, dur=120.0, bpm=120.0):
    bm = BeatMap(np.arange(0.0, dur, 60.0 / bpm), 0, dur)
    n = int(dur * FPS)
    return MusicMap(path="x", sha="x", duration=dur, beatmap=bm, tempo_times=np.array([0.0]), tempo_bpm=np.array([bpm]), drift_pct=0.0,
                    energy=np.full(n, 0.6), bass=np.full(n, 0.5), onsets=[], sections=[Section("mid", 0.0, dur)], words=words)


# ───────────────────────── lexicon ─────────────────────────
def test_lexicon_exact_alias_fuzzy_and_unknown_never_fail():
    lex = load_lexicon()
    assert len(lex.entries) >= 260
    assert lex.match("apple")[0].grammar == "fruit_round" and lex.match("Apple")[1] == 1.0
    assert lex.match("x ray")[0].word == "x-ray"                              # alias
    e, c = lex.match("appel")                                                 # ASR spelling noise
    assert e.word == "apple" and 0.78 <= c < 1.0
    unk, c = lex.match("zorblax", "Z")
    assert not unk.known and unk.grammar == "generic_toy" and unk.letter == "Z" and unk.word == "zorblax" and c == 0.0
    assert not lex.match("", "B")[0].known                                    # empty input does not raise


def test_every_lexicon_grammar_exists():
    import catalog.grammars.animal_toy  # noqa: F401
    import catalog.grammars.fruit_round  # noqa: F401
    import catalog.grammars.object_lathe  # noqa: F401
    import catalog.grammars.vehicle  # noqa: F401
    from engine.geom.grammar import GRAMMARS
    assert {e.grammar for e in load_lexicon().entries} <= set(GRAMMARS)


# ───────────────────────── lyrics ─────────────────────────
def test_lyric_blocks_from_whisper_tokens():
    words = song_words([("A", "apple"), ("B", "butterfly"), ("C", "car")]) + song_words([("A", "apple"), ("B", "butterfly")], t0=60.0)
    bl = find_lyric_blocks(words, load_lexicon())
    assert [(b.letter, b.word, b.pass_index) for b in bl] == [("A", "apple", 0), ("B", "butterfly", 0), ("C", "car", 0), ("A", "apple", 1), ("B", "butterfly", 1)]
    b = bl[0]
    assert b.t_letter < b.t_is < b.t_word < b.t_sfx and b.t_end == bl[1].t_letter and b.entry.known
    assert bl[2].t_end > bl[2].t_sfx                                          # last block of a pass gets an estimated end


def test_unknown_sung_word_becomes_generic_toy():
    bl = find_lyric_blocks(song_words([("Q", "qwertyfoo"), ("R", "robot")]), load_lexicon())
    q = bl[0]
    assert q.letter == "Q" and q.word == "qwertyfoo" and not q.entry.known and q.entry.grammar == "generic_toy"
    assert bl[1].word == "robot"


def test_grid_fallback_places_26_letters_on_the_bar_grid():
    bm = BeatMap(np.arange(0.0, 400.0, 0.5), 0, 400.0)
    bl = grid_blocks(bm, load_lexicon(), SeedTree(1).node("g").rng)
    assert [b.letter for b in bl] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert all(b.entry.letter == b.letter for b in bl) and bl[1].t_letter == pytest.approx(bl[0].t_end)


@pytest.mark.skipif(not MUSIC, reason="no music file")
def test_real_song_gives_52_blocks_matching_the_v2_analysis():
    from engine.music.analysis import analyze_music
    mm = analyze_music(MUSIC[0])
    bl = find_lyric_blocks(mm.words, load_lexicon())
    assert len(bl) == 52 and [(b.letter, b.word, b.pass_index) for b in bl] == [(b.letter, b.word, b.pass_index) for b in mm.blocks]


# ───────────────────────── schedule ─────────────────────────
def test_schedule_hits_land_on_beats_and_blocks_tile_the_timeline():
    pairs = [(c, w) for c, w in zip("ABCDE", ["apple", "butterfly", "car", "dinosaur", "eagle"], strict=True)]
    mm = fake_mm(song_words(pairs, step=4.3), dur=40.0, bpm=118.0)
    bl = find_lyric_blocks(mm.words, load_lexicon())
    slots = schedule_blocks(bl, mm.beatmap, SeedTree(5))
    for s in slots:
        fr = s.timeline.frames
        assert 0 < fr["up"] < fr["lo"] < fr["obj"] < fr["cap"] < fr["wipe"] < fr["n"]
        assert max(hit_beat_errors(s, mm.beatmap).values()) < 0.6            # within half a frame of a real beat
    assert all(a.f1 == b.f0 for a, b in zip(slots, slots[1:], strict=False) if a.lyric.pass_index == b.lyric.pass_index)
    again = schedule_blocks(bl, mm.beatmap, SeedTree(5))
    assert [s.timeline.frames for s in again] == [s.timeline.frames for s in slots]
    other = schedule_blocks(bl, mm.beatmap, SeedTree(6))
    assert [s.f0 for s in other] != [s.f0 for s in slots] or [s.timeline.frames for s in other] != [s.timeline.frames for s in slots]


# ───────────────────────── dance ─────────────────────────
def test_moves_are_sampled_deterministic_and_inside_joint_limits():
    def mv(seed):
        with build_context(SeedTree(seed).node("t/move"), ParamLog()):
            return draw_move("m")
    a, b, c = mv(3), mv(3), mv(4)
    assert a == b and a != c and 5 <= len(a.oscs) <= 9
    for beat in np.linspace(0, 16, 80):
        pose = evaluate(a, float(beat), 1.6)
        for k, v in pose.items():
            lo, hi = POSE_LIMITS[k[:-2] if k[-2:] in ("_l", "_r") else k]
            assert lo - 1e-9 <= v <= hi + 1e-9, (k, v)


def test_formations_are_centred_and_choreography_never_repeats_a_move():
    for kind in ("line", "v", "arc", "two_rows", "cluster", "circle", "stagger"):
        with build_context(SeedTree(2).node(f"t/f{kind}")):
            f = formation(kind, 5, "f")
        assert len(f) == 5 and abs(np.mean([x for x, _z, _y in f])) < 1e-6
    mm = fake_mm([], dur=60.0)
    ch = plan_choreo(mm.beatmap, lambda t: 0.7, 4.0, 40.0, 5, SeedTree(7).node("t/choreo"))
    seq = [ch.bars[b].move for b in sorted(ch.bars)]
    assert all(x != y for x, y in zip(seq, seq[1:], strict=False)) and len(set(seq)) > 2
    assert all(abs(o) <= 0.15 for o in ch.offsets)
    pose, pos = ch.pose(2, 12.3)
    assert pose == ch.pose(2, 12.3)[0] and len(pos) == 3                      # pure function of time


@pytest.fixture(scope="module")
def gl_env():
    try:
        ctx = make_context()
    except GLUnavailableError:
        pytest.skip("no OpenGL 3.3 on this machine")
    ga, gb = GL(320, 180, 2, ctx=ctx), GL(320, 180, 2, ctx=ctx)
    return ga, gb, ToyRenderer(ga)


def test_kid_feet_stay_on_the_floor_and_kids_differ(gl_env):
    from engine.creative.kid import KID_SPEC, Kid
    ga, gb, tr = gl_env
    kids = []
    rng = np.random.Generator(np.random.PCG64(4))
    for i in range(3):
        g = G.sample(KID_SPEC, rng)
        with build_context(SeedTree(9).node(f"t/kid{i}"), ParamLog()):
            kids.append(Kid(tr, g))
    try:
        for kid in kids:
            for pose in ({}, {"kn_l": 70.0, "kn_r": 70.0}, {"hip_x_l": 60.0, "kn_l": 40.0}, {"hop": 0.1}):
                joints, root_y = kid.fk(pose)
                lowest = min(float((joints[f"kn_{s}"] @ np.array([0.0, -(kid.foot_drop - kid.g["leg_len"]), 0.0, 1.0]))[1]) for s in ("l", "r")) + root_y
                assert lowest == pytest.approx(pose.get("hop", 0.0), abs=1e-5)       # lowest foot on the floor (or the hop height)
            assert kid.fk({"kn_l": 80.0, "kn_r": 80.0})[1] < kid.fk({})[1]           # crouching lowers the pelvis
        assert len({(k.g["hair"], k.g["top"], k.g["acc"], round(k.g["head_r"], 3)) for k in kids}) == 3
    finally:
        for k in kids:
            k.release()


@pytest.mark.skipif(not MUSIC, reason="no music file")
def test_show_segments_tile_the_song_and_frames_are_pure(gl_env):
    from engine.creative.show import Show
    from engine.music.analysis import analyze_music
    ga, gb, tr = gl_env
    mm = analyze_music(MUSIC[0])
    show = Show(mm, 11)
    segs = show.segments
    assert segs[0].kind == "dance" and segs[0].f0 == 0 and segs[1].kind == "block"
    assert all(a.f1 == b.f0 for a, b in zip(segs, segs[1:], strict=False)) and segs[-1].f1 == show.total_frames
    assert sum(s.kind == "block" for s in segs) == 52
    assert [s.f0 for s in Show(mm, 11).segments] == [s.f0 for s in segs]
    dance = show.renderer(segs[0], tr, ga, gb)
    try:
        order = [0, 20, 60, 100]
        first = {f: dance.render(f).copy() for f in order}
        again = {f: dance.render(f).copy() for f in reversed(order)}
        assert all(np.array_equal(first[f], again[f]) for f in order) and not np.array_equal(first[20], first[60])
    finally:
        dance.release()
